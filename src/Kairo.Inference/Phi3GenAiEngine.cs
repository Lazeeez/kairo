using System.Diagnostics;
using System.Text;
using System.Text.RegularExpressions;
using Kairo.Core;
using Microsoft.ML.OnnxRuntimeGenAI;

namespace Kairo.Inference;

/// <summary>
/// Manages local ONNX Runtime GenAI DirectML SLMs with:
///   - Exclusive VRAM residency across Fast (Qwen2.5-1.5B, 1.34 GB) and Smart (Qwen3-4B, 3.05 GB, or Phi-4-mini 3.8B, 3.41 GB)
///   - Persistent Cross-Turn KV-Cache reuse per ThreadId (appends only delta turn tokens on follow-ups!)
///   - Automatic CPU fallback & ETW model-load telemetry
/// </summary>
public sealed class LocalSlmEngine : IDisposable
{
    public const string FastModelId = "qwen2.5-1.5b-int4-dml";
    public const string SmartModelId = "qwen3-4b-int4-dml";
    public const string Phi4ModelId = "phi-4-mini-int4-dml";

    private static readonly Regex ChatControlTokenRegex = new(
        @"<\|\s*(im_start|im_end|system|assistant|user|end|endoftext|eot_id)\s*\|>",
        RegexOptions.Compiled | RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    private readonly string _modelsRoot;
    private readonly Action<string> _ensureTrusted;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly HashSet<string> _dmlFailedModels = new(StringComparer.OrdinalIgnoreCase);
    private bool _disposed;

    private Model? _model;
    private Tokenizer? _tokenizer;
    private string _loadedModelId = "none";
    private string _loadedProvider = "Unloaded";
    private DateTimeOffset _lastActivityUtc = DateTimeOffset.UtcNow;
    private string? _lastReclaimNote;

    // Persistent multi-turn KV-cache state
    private Generator? _activeGenerator;
    private GeneratorParams? _activeParams;
    private string? _activeThreadId;
    private string? _activeSystemPrompt;
    private int _activeKvTokens;

    public bool IsLoaded => _model != null;
    public string LoadedModelId => _loadedModelId;
    public string LoadedProvider => _loadedProvider;
    public int ActiveKvCacheTokens => _activeKvTokens;
    public DateTimeOffset LastActivityUtc => _lastActivityUtc;
    public TimeSpan IdleDuration => DateTimeOffset.UtcNow - _lastActivityUtc;
    public string? LastReclaimNote => _lastReclaimNote;

    static LocalSlmEngine()
    {
        try
        {
            Environment.SetEnvironmentVariable("ORT_LOG_SEVERITY_LEVEL", "3");
            Microsoft.ML.OnnxRuntime.OrtEnv.Instance().EnvLogLevel =
                Microsoft.ML.OnnxRuntime.OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR;
        }
        catch { }
    }

    /// <param name="modelsRoot">Folder holding the model directories.</param>
    /// <param name="ensureTrusted">Called with the model ID before its files are loaded; throws to refuse.</param>
    public LocalSlmEngine(string modelsRoot, Action<string> ensureTrusted)
    {
        _modelsRoot = modelsRoot;
        _ensureTrusted = ensureTrusted;
    }

    public string GetModelDirectory(string modelId) => modelId switch
    {
        FastModelId => Path.Combine(_modelsRoot, "qwen2.5-1.5b-directml-int4"),
        SmartModelId => Path.Combine(_modelsRoot, "qwen3-4b-directml-int4"),
        Phi4ModelId => Path.Combine(_modelsRoot, "phi-4-mini-directml-int4"),
        _ => Path.Combine(_modelsRoot, "qwen2.5-1.5b-directml-int4")
    };

    public bool ModelExists(string modelId)
    {
        string dir = GetModelDirectory(modelId);
        return File.Exists(Path.Combine(dir, "genai_config.json")) &&
               File.Exists(Path.Combine(dir, "model.onnx")) &&
               File.Exists(Path.Combine(dir, "model.onnx.data"));
    }

    public bool AnyModelExists => ModelExists(FastModelId) || ModelExists(SmartModelId) || ModelExists(Phi4ModelId);

    public string ResolveAvailableModelId(string requestedModelId)
    {
        if (ModelExists(requestedModelId)) return requestedModelId;
        if (requestedModelId == SmartModelId && ModelExists(Phi4ModelId)) return Phi4ModelId;
        if (ModelExists(FastModelId)) return FastModelId;
        if (ModelExists(SmartModelId)) return SmartModelId;
        if (ModelExists(Phi4ModelId)) return Phi4ModelId;
        return requestedModelId;
    }

    /// <summary>
    /// Neutralizes raw chat-template control tokens so user prompts, OCR/clipboard text,
    /// or conversation history cannot break out of a role boundary.
    /// </summary>
    public static string SanitizeChatControlTokens(string? text) =>
        string.IsNullOrEmpty(text)
            ? string.Empty
            : ChatControlTokenRegex.Replace(text, m => $"[{m.Groups[1].Value}]");

    public void ResetKvCache()
    {
        if (_disposed) return;
        _gate.Wait();
        try { ResetKvCacheInternal(); }
        finally { _gate.Release(); }
    }

    private void ResetKvCacheInternal()
    {
        try { _activeGenerator?.Dispose(); } catch { }
        try { _activeParams?.Dispose(); } catch { }
        _activeGenerator = null;
        _activeParams = null;
        _activeThreadId = null;
        _activeSystemPrompt = null;
        _activeKvTokens = 0;
    }

    public void EnsureLoaded(string requestedModelId, bool preferDirectMl)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _gate.Wait();
        try { EnsureLoadedInternal(requestedModelId, preferDirectMl); }
        finally { _gate.Release(); }
    }

    private void EnsureLoadedInternal(string requestedModelId, bool preferDirectMl)
    {
        string modelId = ResolveAvailableModelId(requestedModelId);
        bool wantDml = preferDirectMl && !_dmlFailedModels.Contains(modelId);
        string targetEp = wantDml ? "DmlExecutionProvider" : "CPUExecutionProvider";

        if (_model != null && _loadedModelId == modelId && _loadedProvider == targetEp)
            return;

        UnloadInternal();

        string modelDir = GetModelDirectory(modelId);
        if (!ModelExists(modelId))
            throw new FileNotFoundException($"Local SLM weights not found in '{modelDir}'. {ModelCatalog.InstallHint}");
        _ensureTrusted(modelId);

        if (wantDml)
        {
            try
            {
                var sw = Stopwatch.StartNew();
                using var cfg = new Config(modelDir);
                cfg.ClearProviders();
                cfg.AppendProvider("dml");
                _model = new Model(cfg);
                _tokenizer = new Tokenizer(_model);
                _loadedModelId = modelId;
                _loadedProvider = "DmlExecutionProvider";
                _lastActivityUtc = DateTimeOffset.UtcNow;
                KairoEventSource.Log.ModelLoaded(modelId, _loadedProvider, sw.Elapsed.TotalMilliseconds);
                return;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"[Kairo][DirectML Fallback:{modelId}] {ex.Message}");
                _dmlFailedModels.Add(modelId);
                UnloadInternal();
            }
        }

        var cpuSw = Stopwatch.StartNew();
        using var cpuCfg = new Config(modelDir);
        cpuCfg.ClearProviders();
        _model = new Model(cpuCfg);
        _tokenizer = new Tokenizer(_model);
        _loadedModelId = modelId;
        _loadedProvider = "CPUExecutionProvider";
        KairoEventSource.Log.ModelLoaded(modelId, _loadedProvider, cpuSw.Elapsed.TotalMilliseconds);
    }

    public async Task<GenAiResult> GenerateAsync(
        string requestedModelId,
        string systemPrompt,
        string userPrompt,
        bool preferDirectMl,
        int maxNewTokens = 384,
        Action<string>? onToken = null,
        CancellationToken ct = default,
        IReadOnlyList<ChatTurn>? history = null,
        string? threadId = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        await _gate.WaitAsync(ct);
        try
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return await Task.Run(() =>
            {
                EnsureLoadedInternal(requestedModelId, preferDirectMl);

                // ORT GenAI 0.14.1 supports continuous decoding (multi-turn AppendTokenSequences KV-cache reuse)
                // on CPUExecutionProvider (eliminating expensive CPU re-prefill on battery/fallback), whereas
                // DmlExecutionProvider requires a fresh Generator per turn.
                bool supportsContinuousKv = !_loadedProvider.Contains("Dml", StringComparison.OrdinalIgnoreCase);
                bool canReuseKv = supportsContinuousKv &&
                                  !string.IsNullOrWhiteSpace(threadId) &&
                                  _activeGenerator != null &&
                                  _activeThreadId == threadId &&
                                  _activeSystemPrompt == systemPrompt &&
                                  _activeKvTokens + maxNewTokens < 3072;

                int promptTokens = 0;
                bool kvCacheHit = false;
                var sb = new StringBuilder();
                var sw = Stopwatch.StartNew();

                try
                {
                    if (canReuseKv)
                    {
                        try
                        {
                            // Reset ORT GenAI's EOS done-flag while retaining the warm KV-cache
                            ulong curLen = _activeGenerator!.TokenCount();
                            if (_activeGenerator.IsDone() && curLen > 1)
                            {
                                _activeGenerator.RewindTo(curLen - 1);
                            }
                            string delta = FormatDeltaUserTurn(_loadedModelId, userPrompt, includeClosingEnd: true);
                            using var deltaSeq = _tokenizer!.Encode(delta);
                            promptTokens = (int)deltaSeq[0].Length;
                            _activeGenerator.AppendTokenSequences(deltaSeq);
                            _activeKvTokens = (int)_activeGenerator.TokenCount();
                            kvCacheHit = true;
                        }
                        catch
                        {
                            // If KV-cache append fails, rebuild cleanly
                            ResetKvCacheInternal();
                            canReuseKv = false;
                            promptTokens = 0;
                        }
                    }

                    if (!canReuseKv)
                    {
                        ResetKvCacheInternal();
                        string fullPrompt = FormatChatPrompt(_loadedModelId, systemPrompt, userPrompt, history);
                        using var sequences = _tokenizer!.Encode(fullPrompt);
                        promptTokens = (int)sequences[0].Length;

                        _activeParams = new GeneratorParams(_model!);
                        _activeParams.SetSearchOption("max_length", 3584);
                        _activeParams.SetSearchOption("temperature", 0.25);
                        _activeParams.SetSearchOption("top_p", 0.9);
                        _activeParams.SetSearchOption("repetition_penalty", 1.08);
                        _activeParams.SetSearchOption("do_sample", true);

                        _activeGenerator = new Generator(_model!, _activeParams);
                        _activeGenerator.AppendTokenSequences(sequences);
                        _activeThreadId = threadId;
                        _activeSystemPrompt = systemPrompt;
                        _activeKvTokens = promptTokens;
                    }

                    using var stream = _tokenizer!.CreateStream();
                    double ttftMs = 0;
                    int generatedTokens = 0;

                    while (!_activeGenerator!.IsDone())
                    {
                        ct.ThrowIfCancellationRequested();
                        _activeGenerator.GenerateNextToken();
                        if (_activeGenerator.IsDone())
                            break;

                        var seq = _activeGenerator.GetSequence(0);
                        int nextToken = seq[^1];
                        generatedTokens++;
                        _activeKvTokens++;

                        if (generatedTokens == 1)
                            ttftMs = sw.Elapsed.TotalMilliseconds;

                        string piece = stream.Decode(nextToken);
                        if (!string.IsNullOrEmpty(piece))
                        {
                            sb.Append(piece);
                            onToken?.Invoke(piece);
                        }

                        if (generatedTokens >= maxNewTokens)
                            break;
                    }

                    _lastActivityUtc = DateTimeOffset.UtcNow;
                    sw.Stop();
                    double totalMs = sw.Elapsed.TotalMilliseconds;
                    double decodeSec = Math.Max((totalMs - ttftMs) / 1000.0, 0.001);
                    double tokPerSec = generatedTokens > 1
                        ? (generatedTokens - 1) / decodeSec
                        : generatedTokens / Math.Max(totalMs / 1000.0, 0.001);

                    return new GenAiResult(
                        sb.ToString().Trim(),
                        _loadedModelId,
                        _loadedProvider,
                        promptTokens,
                        generatedTokens,
                        Math.Round(ttftMs, 2),
                        Math.Round(totalMs, 2),
                        Math.Round(tokPerSec, 2),
                        kvCacheHit);
                }
                catch
                {
                    ResetKvCacheInternal();
                    throw;
                }
                finally
                {
                    if (!supportsContinuousKv || string.IsNullOrWhiteSpace(threadId))
                        ResetKvCacheInternal();
                }
            }, ct);
        }
        finally
        {
            _gate.Release();
        }
    }

    internal static string FormatDeltaUserTurn(string modelId, string userPrompt, bool includeClosingEnd = false)
    {
        string safeUser = SanitizeChatControlTokens(userPrompt);
        bool isQwen3 = modelId.Contains("qwen3", StringComparison.OrdinalIgnoreCase);
        if (modelId.Contains("qwen", StringComparison.OrdinalIgnoreCase))
        {
            bool wantThink = isQwen3 && safeUser.Contains("/think", StringComparison.OrdinalIgnoreCase);
            string cleanPrompt = wantThink ? safeUser.Replace("/think", "", StringComparison.OrdinalIgnoreCase).Trim() : safeUser;
            string assistantPrefix = isQwen3 && !wantThink ? "<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_start|>assistant\n";
            return includeClosingEnd
                ? $"<|im_end|>\n<|im_start|>user\n{cleanPrompt}<|im_end|>\n{assistantPrefix}"
                : $"\n<|im_start|>user\n{cleanPrompt}<|im_end|>\n{assistantPrefix}";
        }
        return includeClosingEnd
            ? $"<|end|><|user|>{safeUser}<|end|><|assistant|>"
            : $"<|user|>{safeUser}<|end|><|assistant|>";
    }

    internal static string FormatChatPrompt(
        string modelId, string systemPrompt, string userPrompt, IReadOnlyList<ChatTurn>? history)
    {
        string safeSystem = SanitizeChatControlTokens(systemPrompt);
        string safeUser = SanitizeChatControlTokens(userPrompt);
        var sb = new StringBuilder();
        bool isQwen = modelId.Contains("qwen", StringComparison.OrdinalIgnoreCase);
        bool isQwen3 = modelId.Contains("qwen3", StringComparison.OrdinalIgnoreCase);

        if (isQwen)
        {
            sb.Append($"<|im_start|>system\n{safeSystem}<|im_end|>\n");
            if (history != null)
            {
                foreach (var turn in history.TakeLast(6))
                {
                    string role = turn.Role.Equals("assistant", StringComparison.OrdinalIgnoreCase) ? "assistant" : "user";
                    string sanitizedTurn = SanitizeChatControlTokens(turn.Content);
                    string content = sanitizedTurn.Length > 700 ? sanitizedTurn[..700] + "..." : sanitizedTurn;
                    sb.Append($"<|im_start|>{role}\n{content}<|im_end|>\n");
                }
            }
            bool wantThink = isQwen3 && safeUser.Contains("/think", StringComparison.OrdinalIgnoreCase);
            string cleanPrompt = wantThink ? safeUser.Replace("/think", "", StringComparison.OrdinalIgnoreCase).Trim() : safeUser;
            string assistantPrefix = isQwen3 && !wantThink ? "<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_start|>assistant\n";
            sb.Append($"<|im_start|>user\n{cleanPrompt}<|im_end|>\n{assistantPrefix}");
            return sb.ToString();
        }

        sb.Append($"<|system|>{safeSystem}<|end|>");
        if (history != null)
        {
            foreach (var turn in history.TakeLast(6))
            {
                string role = turn.Role.Equals("assistant", StringComparison.OrdinalIgnoreCase) ? "assistant" : "user";
                string sanitizedTurn = SanitizeChatControlTokens(turn.Content);
                string content = sanitizedTurn.Length > 700 ? sanitizedTurn[..700] + "..." : sanitizedTurn;
                sb.Append($"<|{role}|>{content}<|end|>");
            }
        }
        sb.Append($"<|user|>{safeUser}<|end|><|assistant|>");
        return sb.ToString();
    }

    /// <summary>
    /// Game- &amp; App-Aware Idle VRAM Reclamation:
    /// Automatically unloads resident DirectML GPU weights when a fullscreen Direct3D game/app launches,
    /// external GPU VRAM demand leaves &lt;900 MB free, or Kairo sits idle beyond <paramref name="idleTimeout"/>.
    /// Non-blocking: skips cleanly if an inference is currently active.
    /// </summary>
    public bool TryReclaimVramIfIdleOrContended(HardwareSnapshot hw, TimeSpan idleTimeout, out string? reason)
    {
        reason = null;
        if (_disposed || !IsLoaded || !_loadedProvider.Contains("Dml", StringComparison.OrdinalIgnoreCase))
            return false;

        TimeSpan idle = IdleDuration;
        if (hw.IsFullscreenAppActive && idle >= TimeSpan.FromSeconds(10))
            reason = $"Fullscreen/Game detected ({hw.FullscreenStateLabel}) while idle {idle.TotalSeconds:F0}s";
        else if (hw.VramBudgetMb > 0 && hw.AvailableVramMb < 900 && idle >= TimeSpan.FromSeconds(15))
            reason = $"External GPU VRAM contention (free DXGI VRAM={hw.AvailableVramMb:F0} MB < 900 MB)";
        else if (idle >= idleTimeout)
            reason = $"GPU SLM idle timeout ({idle.TotalMinutes:F1} min >= {idleTimeout.TotalMinutes:F0} min)";

        if (reason == null) return false;

        // Only reclaim if no generation is actively holding the gate
        if (!_gate.Wait(0)) return false;
        try
        {
            string prevModel = _loadedModelId;
            UnloadInternal();
            _lastReclaimNote = $"Reclaimed {prevModel} VRAM at {DateTime.Now:HH:mm:ss} ({reason})";
            KairoEventSource.Log.VramReclaimed(prevModel, reason, hw.AvailableVramMb);
            return true;
        }
        finally
        {
            _gate.Release();
        }
    }

    public void Unload()
    {
        if (_disposed) return;
        _gate.Wait();
        try { UnloadInternal(); }
        finally { _gate.Release(); }
    }

    private void UnloadInternal()
    {
        ResetKvCacheInternal();
        try { _tokenizer?.Dispose(); } catch { }
        try { _model?.Dispose(); } catch { }
        _tokenizer = null;
        _model = null;
        _loadedModelId = "none";
        _loadedProvider = "Unloaded";
        GC.Collect();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _gate.Wait();
        try
        {
            if (_disposed) return;
            _disposed = true;
            UnloadInternal();
        }
        finally
        {
            _gate.Release();
        }
        _gate.Dispose();
    }
}

public sealed record GenAiResult(
    string Text,
    string ModelId,
    string Provider,
    int PromptTokens,
    int GeneratedTokens,
    double TtftMs,
    double TotalMs,
    double TokensPerSecond,
    bool KvCacheHit = false);
