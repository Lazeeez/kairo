using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text.Json;
using Kairo.Core;
using Microsoft.ML.OnnxRuntime;

namespace Kairo.Inference;

/// <summary>
/// Manages versioned ONNX/GenAI/Whisper models from the model catalog and caches ONNX
/// InferenceSessions with LRU eviction. Every model passes <see cref="EnsureTrusted"/> before it is
/// loaded: the manifest must be signed by a trusted key and the files must match its SHA-256 hashes.
/// Setup trains the small models, so their hashes differ on every PC. It lists them in
/// manifest.local.json, which is used instead of the published manifest.json when it exists.
/// </summary>
public sealed class ModelCatalog : IDisposable
{
    private sealed record CachedSession(InferenceSession Session, string ActualEp, DateTime LastUsedUtc);

    private static bool _ortLogConfigured;
    private readonly ConcurrentDictionary<string, CachedSession> _sessions = new();
    private readonly object _sessionLock = new();

    // Files already hashed by this process. A changed size or write time means hashing again.
    private readonly ConcurrentDictionary<string, (long Length, DateTime WrittenUtc, string Sha256)> _hashes = new(StringComparer.OrdinalIgnoreCase);

    public ManifestTrust Trust { get; }
    public string TrustDetail { get; }

    public string ModelsRoot { get; }
    public ModelManifest Manifest { get; }

    public int LoadedSessionCount => _sessions.Count;

    public ModelCatalog(string? modelsRoot = null, string? trustedKeysDirectory = null, bool? allowUnsigned = null)
    {
        if (!_ortLogConfigured)
        {
            try
            {
                Environment.SetEnvironmentVariable("ORT_LOG_SEVERITY_LEVEL", "3");
                OrtEnv.Instance().EnvLogLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR;
                _ortLogConfigured = true;
            }
            catch { }
        }

        ModelsRoot = ResolveModelsRoot(modelsRoot);
        string manifestPath = ActiveManifest(ModelsRoot);
        if (!File.Exists(manifestPath))
            throw new FileNotFoundException($"Model manifest not found at {manifestPath}. {InstallHint}");

        // Verify and parse the same bytes, so the file cannot change between the two steps.
        byte[] manifestBytes = File.ReadAllBytes(manifestPath);
        Manifest = JsonSerializer.Deserialize<ModelManifest>(manifestBytes.AsSpan(HasUtf8Bom(manifestBytes) ? 3 : 0))
                   ?? throw new InvalidOperationException($"Failed to deserialize {manifestPath}.");

        string sigPath = SignatureOf(manifestPath);
        (Trust, TrustDetail) = ModelTrust.Evaluate(
            manifestBytes, File.Exists(sigPath) ? File.ReadAllText(sigPath) : null, trustedKeysDirectory, allowUnsigned);
        KairoEventSource.Log.ManifestSignatureChecked(Trust is ManifestTrust.ReleaseKey or ManifestTrust.LocalKey, TrustDetail);
    }

    /// <summary>The catalog built on this PC if there is one, else the published one.</summary>
    public static string ActiveManifest(string modelsRoot)
    {
        string local = Path.Combine(modelsRoot, "manifest.local.json");
        return File.Exists(local) ? local : Path.Combine(modelsRoot, "manifest.json");
    }

    private static string SignatureOf(string manifestPath) => Path.ChangeExtension(manifestPath, ".sig");

    private static bool HasUtf8Bom(byte[] b) => b.Length >= 3 && b[0] == 0xEF && b[1] == 0xBB && b[2] == 0xBF;

    /// <summary>
    /// Throws <see cref="ModelTrustException"/> unless the manifest is trusted and the model's files
    /// match it. Files are hashed once per process, or again if they change on disk.
    /// </summary>
    public void EnsureTrusted(string modelId)
    {
        if (Trust == ManifestTrust.Untrusted)
            throw new ModelTrustException($"Model '{modelId}' was not loaded. {TrustDetail}");

        var entry = GetEntry(modelId);
        string path = ResolveFilePath(entry.File);
        RequireHash(modelId, path, entry.Sha256);

        string weightsPath = path + ".data";
        if (!string.IsNullOrWhiteSpace(entry.WeightsSha256))
            RequireHash(modelId, weightsPath, entry.WeightsSha256);
        else if (File.Exists(weightsPath))
            throw new ModelTrustException($"Model '{modelId}' was not loaded: {Path.GetFileName(weightsPath)} is not listed in the manifest.");

        if (entry.Family == "intent_router" && !string.IsNullOrWhiteSpace(Manifest.VocabSha256))
        {
            // Text file: accept either line ending, as for the manifest itself.
            byte[] vocab = File.ReadAllBytes(ResolveFilePath(Manifest.VocabFile));
            if (!new[] { vocab, ModelTrust.Canonicalize(vocab) }.Any(b =>
                    Convert.ToHexString(SHA256.HashData(b)).Equals(Manifest.VocabSha256, StringComparison.OrdinalIgnoreCase)))
                throw new ModelTrustException($"Model '{modelId}' was not loaded: {Manifest.VocabFile} does not match the signed manifest.");
        }

        // The GenAI runtime loads whatever genai_config.json names, so it must name the verified file.
        string configPath = Path.Combine(Path.GetDirectoryName(path)!, "genai_config.json");
        if (!string.IsNullOrWhiteSpace(entry.Directory) && File.Exists(configPath))
        {
            using var config = JsonDocument.Parse(File.ReadAllText(configPath));
            foreach (string name in FindValues(config.RootElement, "filename"))
            {
                if (name != Path.GetFileName(path))
                    throw new ModelTrustException($"Model '{modelId}' was not loaded: genai_config.json points to '{name}', which is not in the manifest.");
            }
        }
    }

    public const string InstallHint = "Close Kairo and run Setup-Kairo.ps1 to install the models.";

    private void RequireHash(string modelId, string path, string expected)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"Model file missing: {path}. {InstallHint}");
        string actual = CachedSha256(path);
        if (!actual.Equals(expected, StringComparison.OrdinalIgnoreCase))
            throw new ModelTrustException(
                $"Model '{modelId}' was not loaded: {Path.GetFileName(path)} does not match the signed manifest (expected SHA-256 {expected}, got {actual}).");
    }

    private string CachedSha256(string path)
    {
        var info = new FileInfo(path);
        if (_hashes.TryGetValue(path, out var known) && known.Length == info.Length && known.WrittenUtc == info.LastWriteTimeUtc)
            return known.Sha256;
        string hash = ComputeSha256(path);
        _hashes[path] = (info.Length, info.LastWriteTimeUtc, hash);
        return hash;
    }

    private static IEnumerable<string> FindValues(JsonElement element, string property)
    {
        if (element.ValueKind == JsonValueKind.Array)
            return element.EnumerateArray().SelectMany(e => FindValues(e, property));
        if (element.ValueKind != JsonValueKind.Object)
            return [];
        return element.EnumerateObject().SelectMany(p =>
            p.Name == property && p.Value.ValueKind == JsonValueKind.String ? [p.Value.GetString()!] : FindValues(p.Value, property));
    }

    public static string ResolveModelsRoot(string? explicitRoot = null)
    {
        if (!string.IsNullOrWhiteSpace(explicitRoot) && Directory.Exists(explicitRoot))
            return Path.GetFullPath(explicitRoot);

        // Search upward from current dir and executable dir
        foreach (var start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
        {
            var dir = new DirectoryInfo(start);
            for (int depth = 0; depth < 8 && dir != null; depth++)
            {
                string candidate = Path.Combine(dir.FullName, "models", "manifest.json");
                if (File.Exists(candidate))
                    return Path.Combine(dir.FullName, "models");
                dir = dir.Parent;
            }
        }
        return Path.Combine(Directory.GetCurrentDirectory(), "models");
    }

    public ModelEntry GetEntry(string modelId) =>
        Manifest.Models.FirstOrDefault(m => m.Id.Equals(modelId, StringComparison.OrdinalIgnoreCase))
        ?? throw new KeyNotFoundException($"Model '{modelId}' not found in manifest.");

    public string ResolveFilePath(string relativePath) =>
        Path.Combine(ModelsRoot, relativePath.Replace('/', Path.DirectorySeparatorChar));

    public IReadOnlyList<ModelCheckResult> VerifyAll(bool verifyLargeWeights = false)
    {
        var results = new List<ModelCheckResult>();
        foreach (var m in Manifest.Models)
        {
            string path = ResolveFilePath(m.File);
            if (!File.Exists(path))
            {
                results.Add(new ModelCheckResult(m.Id, path, false, false, 0, m.Sha256, "MISSING"));
                continue;
            }

            string actual = ComputeSha256(path);
            bool valid = actual.Equals(m.Sha256, StringComparison.OrdinalIgnoreCase);

            // Optionally verify external >2GB weights file when requested
            if (valid && verifyLargeWeights && !string.IsNullOrWhiteSpace(m.WeightsSha256))
            {
                string dataPath = path + ".data";
                if (!File.Exists(dataPath) ||
                    !ComputeSha256(dataPath).Equals(m.WeightsSha256, StringComparison.OrdinalIgnoreCase))
                {
                    valid = false;
                }
            }

            long size = new FileInfo(path).Length;
            results.Add(new ModelCheckResult(m.Id, path, true, valid, size, m.Sha256, actual));
        }
        return results;
    }

    public (InferenceSession Session, string ActualEp) GetOrCreateSession(string modelId, bool preferDirectMl)
    {
        string key = $"{modelId}:{(preferDirectMl ? "DML" : "CPU")}";
        if (_sessions.TryGetValue(key, out var existing))
        {
            _sessions[key] = existing with { LastUsedUtc = DateTime.UtcNow };
            return (existing.Session, existing.ActualEp);
        }

        lock (_sessionLock)
        {
            if (_sessions.TryGetValue(key, out existing))
            {
                _sessions[key] = existing with { LastUsedUtc = DateTime.UtcNow };
                return (existing.Session, existing.ActualEp);
            }

            var entry = GetEntry(modelId);
            string fullPath = ResolveFilePath(entry.File);
            if (!File.Exists(fullPath))
                throw new FileNotFoundException($"Model file missing: {fullPath}. {InstallHint}");

            EnsureTrusted(modelId);

            InferenceSession? session = null;
            string actualEp = "CPUExecutionProvider";

            if (preferDirectMl)
            {
                try
                {
                    var dmlOpts = new SessionOptions
                    {
                        GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                        EnableMemoryPattern = false,
                        ExecutionMode = ExecutionMode.ORT_SEQUENTIAL
                    };
                    dmlOpts.AppendExecutionProvider_DML(0);
                    session = new InferenceSession(fullPath, dmlOpts);
                    actualEp = "DmlExecutionProvider";
                }
                catch
                {
                    // Clean fallback to CPU if DirectML session fails (e.g. quantized op or headless GPU)
                    session = null;
                }
            }

            if (session == null)
            {
                var cpuOpts = new SessionOptions
                {
                    GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                    IntraOpNumThreads = Math.Clamp(Environment.ProcessorCount / 2, 2, 8),
                    InterOpNumThreads = 1
                };
                session = new InferenceSession(fullPath, cpuOpts);
                actualEp = "CPUExecutionProvider";
            }

            _sessions[key] = new CachedSession(session, actualEp, DateTime.UtcNow);
            return (session, actualEp);
        }
    }

    public int EvictIdleSessions(int maxToKeep = 2)
    {
        lock (_sessionLock)
        {
            if (_sessions.Count <= maxToKeep) return 0;
            var victims = _sessions
                .OrderBy(kv => kv.Value.LastUsedUtc)
                .Take(_sessions.Count - maxToKeep)
                .ToList();

            int evicted = 0;
            foreach (var v in victims)
            {
                if (_sessions.TryRemove(v.Key, out var removed))
                {
                    try { removed.Session.Dispose(); } catch { }
                    evicted++;
                }
            }
            return evicted;
        }
    }

    public static string ComputeSha256(string path)
    {
        using var sha = SHA256.Create();
        using var fs = File.OpenRead(path);
        return Convert.ToHexString(sha.ComputeHash(fs)).ToLowerInvariant();
    }

    /// <summary>Whether the manifest carries a valid signature from a trusted key, and which one.</summary>
    public (bool Valid, string Detail) VerifyManifestSignature() =>
        (Trust is ManifestTrust.ReleaseKey or ManifestTrust.LocalKey, TrustDetail);

    /// <summary>
    /// Replaces the active manifest and its signature together, keeping .bak copies for rollback. The new
    /// pair takes effect the next time a catalog is opened, which is also when it is verified.
    /// </summary>
    public static void StageAndPromoteManifest(string modelsRoot, string newManifestJson, string? newSignatureBase64 = null)
    {
        // Validate JSON deserializes cleanly before touching active manifest
        var parsed = JsonSerializer.Deserialize<ModelManifest>(newManifestJson)
                     ?? throw new InvalidDataException("Staged manifest JSON is invalid.");
        if (parsed.Models.Count == 0)
            throw new InvalidDataException("Staged manifest contains zero models.");

        string active = ActiveManifest(modelsRoot);
        string signature = SignatureOf(active);
        File.WriteAllText(active + ".staged", newManifestJson);
        if (newSignatureBase64 != null) File.WriteAllText(signature + ".staged", newSignatureBase64);

        BackUp(active);
        BackUp(signature);
        if (newSignatureBase64 != null) File.Move(signature + ".staged", signature, overwrite: true);
        File.Move(active + ".staged", active, overwrite: true);
    }

    private static void BackUp(string path)
    {
        if (File.Exists(path)) File.Copy(path, path + ".bak", overwrite: true);
        else File.Delete(path + ".bak");
    }

    public static bool RollbackManifest(string modelsRoot)
    {
        string active = ActiveManifest(modelsRoot);
        string signature = SignatureOf(active);
        if (!File.Exists(active + ".bak")) return false;
        if (File.Exists(signature + ".bak")) File.Copy(signature + ".bak", signature, overwrite: true);
        File.Copy(active + ".bak", active, overwrite: true);
        return true;
    }

    public void Dispose()
    {
        foreach (var kv in _sessions)
        {
            try { kv.Value.Session.Dispose(); } catch { }
        }
        _sessions.Clear();
    }
}
