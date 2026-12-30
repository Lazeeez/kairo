using System.Collections.Concurrent;
using System.IO.Pipes;
using System.Security.AccessControl;
using System.Security.Principal;
using System.Text;
using System.Text.Json;
using Kairo.Core;
using Kairo.Inference;

namespace Kairo.Daemon;

/// <summary>
/// Out-of-process Named Pipe JSON-RPC IPC server (\\.\pipe\Kairo.AI.v1) secured with
/// per-user Windows SID ACLs, supporting live streaming token frames, explicit mid-generation
/// cancellation ("cancel"), and a background RAM/VRAM watchdog.
/// </summary>
public sealed class KairoPipeServer : BackgroundService
{
    public const string PipeName = "Kairo.AI.v1";

    private readonly KairoPipeline _pipeline;
    private readonly ILogger<KairoPipeServer> _logger;
    private readonly DateTimeOffset _startedAt = DateTimeOffset.UtcNow;
    private readonly ConcurrentDictionary<string, CancellationTokenSource> _inFlight = new();
    private long _requestsServed;

    public KairoPipeServer(KairoPipeline pipeline, ILogger<KairoPipeServer> logger)
    {
        _pipeline = pipeline;
        _logger = logger;
    }

    /// <summary>
    /// Creates a pipe that only the current user can open and that the user owns. Clients check the
    /// owner, so they refuse a pipe created by someone else. There is no unsecured fallback: if the
    /// ACL cannot be applied, the daemon stops.
    /// </summary>
    /// <param name="pipeName">Name after <c>\\\\.\\pipe\\</c>.</param>
    /// <param name="firstInstance">Fail if another process already serves this name.</param>
    public static NamedPipeServerStream CreateSecuredPipeServer(string pipeName, bool firstInstance)
    {
        var user = WindowsIdentity.GetCurrent().User
                   ?? throw new InvalidOperationException("The current Windows user has no SID.");
        var security = new PipeSecurity();
        security.SetOwner(user);
        security.SetAccessRuleProtection(isProtected: true, preserveInheritance: false);
        security.AddAccessRule(new PipeAccessRule(user, PipeAccessRights.FullControl, AccessControlType.Allow));

        return NamedPipeServerStreamAcl.Create(
            pipeName,
            PipeDirection.InOut,
            NamedPipeServerStream.MaxAllowedServerInstances,
            PipeTransmissionMode.Byte,
            PipeOptions.Asynchronous | (firstInstance ? PipeOptions.FirstPipeInstance : PipeOptions.None),
            inBufferSize: 65536,
            outBufferSize: 65536,
            pipeSecurity: security);
    }

    /// <summary>Resolves a client-supplied bundle name to a new .zip inside the diagnostics folder.</summary>
    public static string ResolveDiagnosticsPath(string logDirectory, string? requested)
    {
        string root = Path.GetFullPath(logDirectory);
        if (string.IsNullOrWhiteSpace(requested))
            return Path.Combine(root, $"kairo-diagnostics-{DateTime.UtcNow:yyyyMMdd-HHmmss}.zip");

        string full = Path.GetFullPath(requested.Trim().Trim('"'), root);
        if (!string.Equals(Path.GetDirectoryName(full), root.TrimEnd('\\'), StringComparison.OrdinalIgnoreCase) ||
            !string.Equals(Path.GetExtension(full), ".zip", StringComparison.OrdinalIgnoreCase) ||
            Path.GetFileName(full).Contains(':'))
            throw new ArgumentException($"Diagnostics can only be written as a .zip file in {root}.");
        return full;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        _logger.LogInformation("Kairo AI Daemon starting on ACL-secured Named Pipe \\\\.\\pipe\\{Pipe}", PipeName);
        _pipeline.Telemetry.RecordEvent("daemon", "Kairo.Daemon started (per-user SID ACL)", new() { ["pipe"] = PipeName });

        _ = Task.Run(() => RunMemoryWatchdogAsync(stoppingToken), stoppingToken);

        bool first = true;
        while (!stoppingToken.IsCancellationRequested)
        {
            NamedPipeServerStream server;
            try
            {
                server = CreateSecuredPipeServer(PipeName, first);
            }
            catch (Exception ex) when (first && ex is IOException or UnauthorizedAccessException)
            {
                throw new InvalidOperationException(
                    $"\\\\.\\pipe\\{PipeName} is already in use, most likely by another Kairo.Daemon. This one is stopping.", ex);
            }
            first = false;
            try
            {
                await server.WaitForConnectionAsync(stoppingToken);
                _ = Task.Run(() => HandleClientAsync(server, stoppingToken), stoppingToken);
            }
            catch (OperationCanceledException)
            {
                await server.DisposeAsync();
                break;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error accepting Named Pipe client connection.");
                await server.DisposeAsync();
                await Task.Delay(250, stoppingToken);
            }
        }
    }

    private async Task HandleClientAsync(NamedPipeServerStream pipe, CancellationToken ct)
    {
        await using (pipe)
        {
            using var reader = new StreamReader(pipe, Encoding.UTF8, leaveOpen: true);
            using var writer = new StreamWriter(pipe, new UTF8Encoding(false), leaveOpen: true) { AutoFlush = true };

            try
            {
                string? line = await reader.ReadLineAsync(ct);
                if (string.IsNullOrWhiteSpace(line)) return;

                var env = JsonSerializer.Deserialize<IpcEnvelope>(line);
                if (env == null)
                {
                    await WriteReplyAsync(writer, new IpcReply("unknown", false, null, "Invalid IPC envelope."));
                    return;
                }

                switch (env.Method)
                {
                    case "health":
                    {
                        await WriteReplyAsync(writer, new IpcReply(env.RequestId, true, JsonSerializer.Serialize(BuildStatus())));
                        break;
                    }
                    case "cancel":
                    {
                        bool cancelled = false;
                        if (_inFlight.TryGetValue(env.RequestId, out var reqCts))
                        {
                            try
                            {
                                reqCts.Cancel();
                                cancelled = true;
                            }
                            catch (ObjectDisposedException)
                            {
                                // Request finished and disposed its CTS concurrently.
                            }
                        }
                        await WriteReplyAsync(writer, new IpcReply(env.RequestId, true, cancelled ? "cancelled" : "not_found"));
                        break;
                    }
                    case "verify_models":
                    {
                        var checks = _pipeline.Catalog.VerifyAll(verifyLargeWeights: false);
                        await WriteReplyAsync(writer, new IpcReply(env.RequestId, true, JsonSerializer.Serialize(checks)));
                        break;
                    }
                    case "infer":
                    {
                        var req = JsonSerializer.Deserialize<KairoRequest>(env.PayloadJson ?? string.Empty);
                        if (req == null)
                        {
                            await WriteReplyAsync(writer, new IpcReply(env.RequestId, false, null, "Missing KairoRequest payload."));
                            break;
                        }

                        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                        _inFlight[req.RequestId] = linkedCts;
                        try
                        {
                            var response = await _pipeline.ExecuteAsync(req, onToken: token =>
                            {
                                try
                                {
                                    var chunk = new IpcReply(env.RequestId, true, token, "__token__");
                                    lock (writer) { writer.WriteLine(JsonSerializer.Serialize(chunk)); }
                                }
                                catch (Exception ex) when (ex is IOException or ObjectDisposedException)
                                {
                                    try { linkedCts.Cancel(); } catch (ObjectDisposedException) { }
                                }
                                catch { }
                            }, linkedCts.Token);

                            Interlocked.Increment(ref _requestsServed);
                            await WriteReplyAsync(writer, new IpcReply(env.RequestId, true, JsonSerializer.Serialize(response), "__done__"));
                        }
                        catch (OperationCanceledException)
                        {
                            await WriteReplyAsync(writer, new IpcReply(env.RequestId, false, null, "Generation cancelled by client."));
                        }
                        finally
                        {
                            _inFlight.TryRemove(req.RequestId, out _);
                        }
                        break;
                    }
                    case "transcribe":
                    {
                        var pcm = JsonSerializer.Deserialize<float[]>(env.PayloadJson ?? "[]") ?? Array.Empty<float>();
                        var (text, lang, ms) = await _pipeline.Whisper.TranscribeAsync(pcm, "auto", ct);
                        var payload = JsonSerializer.Serialize(new { text, language = lang, latencyMs = ms });
                        await WriteReplyAsync(writer, new IpcReply(env.RequestId, true, payload));
                        break;
                    }
                    case "export_diagnostics":
                    {
                        string outPath = ResolveDiagnosticsPath(_pipeline.Telemetry.LogDirectory, env.PayloadJson);
                        var hw = _pipeline.Hardware.Sample();
                        var checks = _pipeline.Catalog.VerifyAll(false);
                        string zip = _pipeline.Telemetry.ExportDiagnosticBundle(outPath, hw, checks, BuildStatus());
                        await WriteReplyAsync(writer, new IpcReply(env.RequestId, true, zip));
                        break;
                    }
                    case "evict_sessions":
                    {
                        int evicted = _pipeline.Catalog.EvictIdleSessions(1);
                        await WriteReplyAsync(writer, new IpcReply(env.RequestId, true, evicted.ToString()));
                        break;
                    }
                    default:
                        await WriteReplyAsync(writer, new IpcReply(env.RequestId, false, null, $"Unknown method '{env.Method}'."));
                        break;
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "IPC client handler error.");
                try { await WriteReplyAsync(writer, new IpcReply("error", false, null, ex.Message)); } catch { }
            }
        }
    }

    private async Task RunMemoryWatchdogAsync(CancellationToken ct)
    {
        var idleVramTimeout = TimeSpan.FromMinutes(5);
        while (!ct.IsCancellationRequested)
        {
            await Task.Delay(TimeSpan.FromSeconds(20), ct);
            try
            {
                var hw = _pipeline.Hardware.Sample();

                // 1. Game/App-aware idle GPU VRAM reclamation (releases 1.3–3.4 GB DirectML weights cleanly)
                if (_pipeline.Slm.TryReclaimVramIfIdleOrContended(hw, idleVramTimeout, out string? vramReason))
                {
                    _logger.LogWarning("Reclaimed GPU VRAM: {Reason}", vramReason);
                    _pipeline.Telemetry.RecordEvent("watchdog", $"Reclaimed GPU VRAM: {vramReason}",
                        new() { ["freeVramMb"] = hw.AvailableVramMb, ["fullscreen"] = hw.IsFullscreenAppActive });
                }

                // 2. System RAM pressure LRU eviction for helper ONNX sessions
                if (hw.AvailableRamMb < 1800)
                {
                    int evicted = _pipeline.Catalog.EvictIdleSessions(1);
                    if (evicted > 0)
                    {
                        KairoEventSource.Log.SessionsEvicted(evicted, hw.AvailableRamMb);
                        _logger.LogWarning("Low RAM ({Ram:F0} MB): evicted {Count} idle ONNX sessions.", hw.AvailableRamMb, evicted);
                        _pipeline.Telemetry.RecordEvent("watchdog", "Evicted idle sessions due to low RAM",
                            new() { ["availRamMb"] = hw.AvailableRamMb, ["evicted"] = evicted });
                    }
                }
            }
            catch { }
        }
    }

    private DaemonStatus BuildStatus() => new(
        Version: "4.1.1",
        CatalogVersion: _pipeline.Catalog.Manifest.CatalogVersion,
        StartedAtUtc: _startedAt,
        RequestsServed: Interlocked.Read(ref _requestsServed),
        LocalLlmLoaded: _pipeline.Slm.IsLoaded,
        LocalLlmProvider: $"{_pipeline.Slm.LoadedModelId} ({_pipeline.Slm.LoadedProvider})",
        WhisperLoaded: _pipeline.Whisper.IsLoaded,
        LoadedOnnxSessions: _pipeline.Catalog.LoadedSessionCount,
        Hardware: _pipeline.Hardware.Sample(),
        VectorStoreBackend: _pipeline.Rag.BackendName,
        LastVramReclaimNote: _pipeline.Slm.LastReclaimNote);

    private static Task WriteReplyAsync(StreamWriter writer, IpcReply reply)
    {
        lock (writer)
        {
            writer.WriteLine(JsonSerializer.Serialize(reply));
        }
        return Task.CompletedTask;
    }
}
