using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text.Json;
using Kairo.Core;
using Microsoft.ML.OnnxRuntime;

namespace Kairo.Inference;

/// <summary>
/// Manages versioned ONNX/GenAI/Whisper models from manifest.json, enforces SHA-256
/// integrity verification, and caches ONNX InferenceSessions with LRU eviction.
/// </summary>
public sealed class ModelCatalog : IDisposable
{
    private sealed record CachedSession(InferenceSession Session, string ActualEp, DateTime LastUsedUtc);

    private static bool _ortLogConfigured;
    private readonly ConcurrentDictionary<string, CachedSession> _sessions = new();
    private readonly object _sessionLock = new();

    public string ModelsRoot { get; }
    public ModelManifest Manifest { get; }

    public int LoadedSessionCount => _sessions.Count;

    public ModelCatalog(string? modelsRoot = null)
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
        string manifestPath = Path.Combine(ModelsRoot, "manifest.json");
        if (!File.Exists(manifestPath))
            throw new FileNotFoundException($"Model manifest not found at {manifestPath}. Run python/setup_models.py first.");

        string json = File.ReadAllText(manifestPath);
        Manifest = JsonSerializer.Deserialize<ModelManifest>(json)
                   ?? throw new InvalidOperationException("Failed to deserialize models/manifest.json.");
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

    public (InferenceSession Session, string ActualEp) GetOrCreateSession(string modelId, bool preferDirectMl, bool verifyHash = false)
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
                throw new FileNotFoundException($"ONNX model file missing: {fullPath}");

            if (verifyHash)
            {
                string hash = ComputeSha256(fullPath);
                if (!hash.Equals(entry.Sha256, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"SHA-256 mismatch for model '{modelId}'. Expected {entry.Sha256}, got {hash}.");
            }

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

    /// <summary>
    /// Verifies the ECDSA P-256 cryptographic signature (models/manifest.sig) against
    /// models/manifest_pubkey.pem to guarantee catalog authenticity, not just integrity.
    /// </summary>
    public (bool Valid, string Detail) VerifyManifestSignature()
    {
        string manifestPath = Path.Combine(ModelsRoot, "manifest.json");
        string pubKeyPath = Path.Combine(ModelsRoot, "manifest_pubkey.pem");
        string sigPath = Path.Combine(ModelsRoot, "manifest.sig");

        if (!File.Exists(pubKeyPath) || !File.Exists(sigPath))
        {
            KairoEventSource.Log.ManifestSignatureChecked(false, "Missing manifest_pubkey.pem or manifest.sig");
            return (false, "Signature or public key missing.");
        }

        try
        {
            byte[] manifestBytes = File.ReadAllBytes(manifestPath);
            byte[] sigBytes = Convert.FromBase64String(File.ReadAllText(sigPath).Trim());
            string pubPem = File.ReadAllText(pubKeyPath);

            using var ecdsa = ECDsa.Create();
            ecdsa.ImportFromPem(pubPem);
            bool ok = ecdsa.VerifyData(manifestBytes, sigBytes, HashAlgorithmName.SHA256, DSASignatureFormat.Rfc3279DerSequence);
            string msg = ok ? "ECDSA P-256 signature valid" : "ECDSA P-256 signature INVALID (tampered manifest)";
            KairoEventSource.Log.ManifestSignatureChecked(ok, msg);
            return (ok, msg);
        }
        catch (Exception ex)
        {
            KairoEventSource.Log.ManifestSignatureChecked(false, ex.Message);
            return (false, $"Signature verification error: {ex.Message}");
        }
    }

    /// <summary>
    /// Atomically stages a new manifest.json with a .bak rollback snapshot.
    /// </summary>
    public static void StageAndPromoteManifest(string modelsRoot, string newManifestJson)
    {
        string active = Path.Combine(modelsRoot, "manifest.json");
        string staged = Path.Combine(modelsRoot, "manifest.json.staged");
        string backup = Path.Combine(modelsRoot, "manifest.json.bak");

        // Validate JSON deserializes cleanly before touching active manifest
        var parsed = JsonSerializer.Deserialize<ModelManifest>(newManifestJson)
                     ?? throw new InvalidDataException("Staged manifest JSON is invalid.");
        if (parsed.Models.Count == 0)
            throw new InvalidDataException("Staged manifest contains zero models.");

        File.WriteAllText(staged, newManifestJson);
        if (File.Exists(active))
            File.Copy(active, backup, overwrite: true);
        File.Move(staged, active, overwrite: true);
    }

    public static bool RollbackManifest(string modelsRoot)
    {
        string active = Path.Combine(modelsRoot, "manifest.json");
        string backup = Path.Combine(modelsRoot, "manifest.json.bak");
        if (!File.Exists(backup)) return false;
        File.Copy(backup, active, overwrite: true);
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
