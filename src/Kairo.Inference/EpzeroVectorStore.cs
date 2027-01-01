using System.Diagnostics;
using System.Numerics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Kairo.Core;

namespace Kairo.Inference;

public sealed record RagChunkPayload(int ChunkIndex, string Text, float[] Embedding);

public sealed record RagSearchHit(
    string SourceFile,
    int ChunkIndex,
    string Text,
    double Similarity,
    double RrfScore = 0,
    string SourceType = "doc");

/// <summary>The local document store could not complete a request. Nothing was silently dropped.</summary>
public sealed class VectorStoreException(string message, Exception? inner = null) : Exception(message, inner);

public interface IVectorStore : IDisposable
{
    string BackendName { get; }
    bool IsEpzeroActive { get; }
    int ChunkCount { get; }
    VectorStoreHealth GetHealth();
    IReadOnlyList<RagSourceInfo> ListSources();
    (int Added, double ElapsedMs) UpsertSource(
        string sourceFile, string sourcePath, string sourceType, string sha256, IReadOnlyList<RagChunkPayload> chunks);
    (IReadOnlyList<RagSearchHit> Hits, double ElapsedMs, string EffectiveMode) Search(
        float[]? queryEmbedding, string queryText, int topK = 4, string mode = "hybrid", string? sourceTypeFilter = null);
    int RemoveSource(string sourceFile);
    double MaintainAndCheckpoint();
    void Clear();
}

/// <summary>
/// Primary local vector store backed by Epzero C++20 (AVX2/NEON SIMD HNSW + BM25 + RRF + CRC32C WAL)
/// over a zero-port persistent stdio JSON-RPC bridge (<c>python/epzero_worker.py</c>).
/// </summary>
public sealed class EpzeroVectorStore : IVectorStore
{
    private readonly string _storeDir;
    private readonly string _workerScript;
    private readonly int _dim;
    private readonly TimeSpan _rpcTimeout;
    private readonly object _rpcLock = new();
    private Process? _proc;
    private StreamWriter? _stdin;
    private StreamReader? _stdout;
    private bool _available;
    private string _simd = "unknown";
    private string _version = "unknown";
    private int _cachedChunkCount;
    private string _lastStderr = "";

    /// <summary>Why the worker could not start, for messages shown to the user.</summary>
    public string? StartError { get; private set; }

    public string BackendName => _available
        ? $"Epzero {_version} C++20 ({_simd.ToUpperInvariant()} HNSW + BM25 + WAL)"
        : "Epzero (Unavailable)";
    public bool IsEpzeroActive => _available;

    /// <summary>
    /// Asks the worker each time: another Kairo process (the app, the CLI) may have indexed files
    /// since this one started. The worker answers from a small index file without taking the lock.
    /// </summary>
    public int ChunkCount
    {
        get
        {
            try { RefreshCount(); } catch (VectorStoreException) { }
            return _cachedChunkCount;
        }
    }

    public EpzeroVectorStore(string storeDir, string? workerScriptPath = null, int dim = 384, TimeSpan? rpcTimeout = null)
    {
        _storeDir = storeDir;
        _dim = dim;
        _rpcTimeout = rpcTimeout ?? TimeSpan.FromSeconds(30);
        _workerScript = workerScriptPath ?? LocateWorkerScript();
        TryStartWorker();
    }

    public static string LocateWorkerScript()
    {
        var candidates = new[]
        {
            Path.Combine(AppContext.BaseDirectory, "python", "epzero_worker.py"),
            Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "python", "epzero_worker.py")),
            Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "python", "epzero_worker.py")),
            Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "python", "epzero_worker.py")),
            Path.Combine(Directory.GetCurrentDirectory(), "python", "epzero_worker.py")
        };
        foreach (string c in candidates)
        {
            if (File.Exists(c)) return c;
        }
        return candidates[^1];
    }

    private bool TryStartWorker()
    {
        if (!File.Exists(_workerScript))
        {
            StartError = $"worker script not found: {_workerScript}";
            return false;
        }

        lock (_rpcLock)
        {
            StopWorkerUnsafe();
            try
            {
                var psi = new ProcessStartInfo(Environment.GetEnvironmentVariable("KAIRO_PYTHON") is { Length: > 0 } py ? py : "python")
                {
                    ArgumentList = { _workerScript, _storeDir, _dim.ToString(System.Globalization.CultureInfo.InvariantCulture) },
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    StandardInputEncoding = new UTF8Encoding(false),
                    StandardOutputEncoding = new UTF8Encoding(false),
                    StandardErrorEncoding = new UTF8Encoding(false)
                };
                psi.Environment["PYTHONUTF8"] = "1";
                psi.Environment["PYTHONIOENCODING"] = "utf-8";
                _proc = Process.Start(psi);
                if (_proc == null) return false;
                _stdin = _proc.StandardInput;
                _stdout = _proc.StandardOutput;
                // Drain stderr: a full pipe would block the worker, and the last line explains failures.
                _lastStderr = "";
                _proc.ErrorDataReceived += (_, e) => { if (!string.IsNullOrWhiteSpace(e.Data)) _lastStderr = e.Data; };
                _proc.BeginErrorReadLine();

                var readTask = _stdout.ReadLineAsync();
                if (!readTask.Wait(TimeSpan.FromSeconds(20)) || string.IsNullOrWhiteSpace(readTask.Result))
                {
                    _proc.WaitForExit(500);
                    StartError = _lastStderr.Length > 0 ? _lastStderr : "the worker did not start in time";
                    StopWorkerUnsafe();
                    return false;
                }

                using var doc = JsonDocument.Parse(readTask.Result);
                if (doc.RootElement.TryGetProperty("ready", out var r) && r.GetBoolean())
                {
                    _available = true;
                    _version = doc.RootElement.TryGetProperty("version", out var v) ? v.GetString() ?? "1.4.0" : "1.4.0";
                    _simd = doc.RootElement.TryGetProperty("simd", out var s) ? s.GetString() ?? "avx2" : "avx2";
                    StartError = null;
                    return true;
                }
            }
            catch (Exception ex)
            {
                StartError = ex.Message;
                StopWorkerUnsafe();
            }
            return false;
        }
    }

    /// <summary>Sends one request. Throws <see cref="VectorStoreException"/> unless the worker reports success.</summary>
    private JsonDocument CallRpc(object payload)
    {
        lock (_rpcLock)
        {
            if ((!_available || _proc == null || _proc.HasExited) && !TryStartWorker())
                throw new VectorStoreException($"The Epzero worker could not start ({StartError}).");

            string? line;
            try
            {
                _stdin!.WriteLine(JsonSerializer.Serialize(payload));
                _stdin.Flush();
                var readTask = _stdout!.ReadLineAsync();
                if (!readTask.Wait(_rpcTimeout))
                {
                    StopWorkerUnsafe();
                    throw new VectorStoreException($"The Epzero worker timed out after {_rpcTimeout.TotalSeconds:0.#}s. {_lastStderr}".Trim());
                }
                line = readTask.Result;
            }
            catch (VectorStoreException)
            {
                throw;
            }
            catch (AggregateException ex) when (ex.InnerException is IOException or ObjectDisposedException)
            {
                StopWorkerUnsafe();
                throw new VectorStoreException($"The Epzero worker stopped unexpectedly. {_lastStderr}".Trim(), ex.InnerException);
            }
            catch (Exception ex) when (ex is IOException or ObjectDisposedException)
            {
                StopWorkerUnsafe();
                throw new VectorStoreException($"The Epzero worker stopped unexpectedly. {_lastStderr}".Trim(), ex);
            }
            if (string.IsNullOrWhiteSpace(line))
            {
                StopWorkerUnsafe();
                throw new VectorStoreException($"The Epzero worker stopped unexpectedly. {_lastStderr}".Trim());
            }

            JsonDocument doc;
            try
            {
                doc = JsonDocument.Parse(line);
            }
            catch (JsonException ex)
            {
                StopWorkerUnsafe();
                throw new VectorStoreException($"The Epzero worker returned malformed JSON. {_lastStderr}".Trim(), ex);
            }
            if (doc.RootElement.TryGetProperty("ok", out var ok) && ok.ValueKind == JsonValueKind.True)
                return doc;
            using (doc)
            {
                string error = doc.RootElement.TryGetProperty("error", out var e) ? e.GetString() ?? "" : "";
                throw new VectorStoreException(error.Length > 0 ? error : "The Epzero worker reported an unknown error.");
            }
        }
    }

    private void RefreshCount()
    {
        using var doc = CallRpc(new { op = "count" });
        _cachedChunkCount = doc.RootElement.GetProperty("chunk_count").GetInt32();
    }

    public VectorStoreHealth GetHealth()
    {
        JsonDocument reply;
        try
        {
            reply = CallRpc(new { op = "health" });
        }
        catch (VectorStoreException ex)
        {
            return new VectorStoreHealth(BackendName, _available, _version, _simd, "unavailable", false, _cachedChunkCount, 0, ex.Message);
        }
        using var doc = reply;
        var root = doc.RootElement;
        _cachedChunkCount = root.TryGetProperty("chunk_count", out var cc) ? cc.GetInt32() : 0;
        int srcCount = root.TryGetProperty("source_count", out var sc) ? sc.GetInt32() : 0;
        string advice = "Healthy";
        if (root.TryGetProperty("hnsw_health", out var hh) && hh.ValueKind == JsonValueKind.Object &&
            hh.TryGetProperty("advice", out var adv) && adv.ValueKind == JsonValueKind.Array && adv.GetArrayLength() > 0)
        {
            advice = adv[0].GetString() ?? "Healthy";
        }
        return new VectorStoreHealth(
            root.TryGetProperty("backend", out var b) ? b.GetString() ?? BackendName : BackendName,
            true,
            root.TryGetProperty("version", out var v) ? v.GetString() ?? _version : _version,
            root.TryGetProperty("simd_level", out var s) ? s.GetString() ?? _simd : _simd,
            root.TryGetProperty("machine", out var m) ? m.GetString() ?? "" : "",
            root.TryGetProperty("is_durable", out var d) && d.GetBoolean(),
            _cachedChunkCount,
            srcCount,
            advice, "Windows profile permissions, unencrypted index");
    }

    public IReadOnlyList<RagSourceInfo> ListSources()
    {
        using var doc = CallRpc(new { op = "list_sources" });
        var arr = doc.RootElement.GetProperty("sources");
        var list = new List<RagSourceInfo>();
        foreach (var el in arr.EnumerateArray())
        {
            list.Add(new RagSourceInfo(
                el.GetProperty("source_file").GetString() ?? "",
                el.GetProperty("source_path").GetString() ?? "",
                el.GetProperty("source_type").GetString() ?? "doc",
                el.GetProperty("sha256").GetString() ?? "",
                el.GetProperty("chunk_count").GetInt32(),
                el.GetProperty("indexed_utc").GetString() ?? ""));
        }
        return list;
    }

    public (int Added, double ElapsedMs) UpsertSource(
        string sourceFile, string sourcePath, string sourceType, string sha256, IReadOnlyList<RagChunkPayload> chunks)
    {
        var payload = new
        {
            op = "upsert",
            source_file = sourceFile,
            source_path = sourcePath,
            source_type = sourceType,
            sha256,
            chunks = chunks.Select(c => new { chunk_index = c.ChunkIndex, text = c.Text, embedding = c.Embedding }).ToArray()
        };
        using var doc = CallRpc(payload);
        int added = doc.RootElement.TryGetProperty("added", out var a) ? a.GetInt32() : 0;
        double ms = doc.RootElement.TryGetProperty("elapsed_ms", out var e) ? e.GetDouble() : 0;
        RefreshCount();
        return (added, ms);
    }

    public (IReadOnlyList<RagSearchHit> Hits, double ElapsedMs, string EffectiveMode) Search(
        float[]? queryEmbedding, string queryText, int topK = 4, string mode = "hybrid", string? sourceTypeFilter = null)
    {
        object? where = string.IsNullOrWhiteSpace(sourceTypeFilter)
            ? null
            : new Dictionary<string, string> { ["source_type"] = sourceTypeFilter };

        var payload = new
        {
            op = "search",
            vector = queryEmbedding,
            query_text = queryText,
            top_k = topK,
            mode,
            where
        };
        using var doc = CallRpc(payload);
        var arr = doc.RootElement.GetProperty("hits");

        var hits = new List<RagSearchHit>();
        foreach (var el in arr.EnumerateArray())
        {
            hits.Add(new RagSearchHit(
                el.GetProperty("source_file").GetString() ?? "",
                el.GetProperty("chunk_index").GetInt32(),
                el.GetProperty("text").GetString() ?? "",
                el.GetProperty("similarity").GetDouble(),
                el.GetProperty("score").GetDouble(),
                el.TryGetProperty("source_type", out var st) ? st.GetString() ?? "doc" : "doc"));
        }
        double ms = doc.RootElement.TryGetProperty("elapsed_ms", out var e) ? e.GetDouble() : 0;
        string effMode = doc.RootElement.TryGetProperty("mode", out var em) ? em.GetString() ?? mode : mode;
        return (hits, ms, effMode);
    }

    public int RemoveSource(string sourceFile)
    {
        using var doc = CallRpc(new { op = "remove_source", source_file = sourceFile });
        int removed = doc.RootElement.TryGetProperty("removed", out var r) ? r.GetInt32() : 0;
        RefreshCount();
        return removed;
    }

    public double MaintainAndCheckpoint()
    {
        using var doc = CallRpc(new { op = "maintain" });
        return doc.RootElement.TryGetProperty("elapsed_ms", out var e) ? e.GetDouble() : 0;
    }

    public void Clear()
    {
        using var _ = CallRpc(new { op = "clear" });
        _cachedChunkCount = 0;
    }

    private void StopWorkerUnsafe()
    {
        _available = false;
        try
        {
            if (_stdin != null && _proc != null && !_proc.HasExited)
            {
                _stdin.WriteLine("{\"op\":\"shutdown\"}");
                _stdin.Flush();
                _proc.WaitForExit(5000);
            }
        }
        catch { }
        try { if (_proc != null && !_proc.HasExited) _proc.Kill(entireProcessTree: true); } catch { }
        try { _proc?.Dispose(); } catch { }
        _proc = null;
        _stdin = null;
        _stdout = null;
    }

    public void Dispose()
    {
        lock (_rpcLock) StopWorkerUnsafe();
    }
}

/// <summary>
/// Zero-dependency hardware-SIMD (<see cref="Vector{T}"/>) + BM25 Hybrid RRF fallback vector store
/// used automatically if neither native <c>epzero_c.dll</c> nor Python/Epzero is available.
/// Persists chunks to DPAPI-encrypted <c>rag_index_fallback.dat</c> scoped to the current Windows user.
/// </summary>
public sealed class InMemorySimdVectorStore : IVectorStore
{
    private sealed record StoredChunk(string SourceFile, string SourcePath, string SourceType, string Sha256, int ChunkIndex, string Text, float[] Embedding, string IndexedUtc);

    private static readonly byte[] DpapiEntropy = "Kairo.RagFallback.v1"u8.ToArray();

    private readonly string _indexPath;
    private readonly string _legacyPlaintextPath;
    private readonly string? _reason;
    private readonly Mutex _mutex;
    private readonly List<StoredChunk> _chunks = [];
    private (DateTime WrittenUtc, long Length) _loadedVersion;

    public string BackendName => $"Built-in SIMD Fallback (Vector<{Vector<float>.Count}f> + keyword RRF)";
    public bool IsEpzeroActive => false;
    public int ChunkCount => Locked(() => _chunks.Count);

    /// <param name="storageDir">Folder holding DPAPI-encrypted <c>rag_index_fallback.dat</c>.</param>
    /// <param name="reason">Why Epzero is not in use, shown in the store's health line.</param>
    public InMemorySimdVectorStore(string storageDir, string? reason = null)
    {
        Directory.CreateDirectory(storageDir);
        string fullDir = Path.GetFullPath(storageDir);
        _indexPath = Path.Combine(fullDir, "rag_index_fallback.dat");
        _legacyPlaintextPath = Path.Combine(fullDir, "rag_index_fallback.json");
        _reason = reason;
        byte[] id = SHA256.HashData(Encoding.UTF8.GetBytes(_indexPath.ToUpperInvariant()));
        _mutex = new Mutex(false, @"Local\Kairo.RagFallback." + Convert.ToHexString(id, 0, 8));

        // Eagerly migrate legacy plaintext rag_index_fallback.json under the cross-process lock.
        if (File.Exists(_legacyPlaintextPath))
        {
            try { Locked(() => 0); } catch (VectorStoreException) { }
        }
    }

    /// <summary>
    /// Runs one operation while no other thread or Kairo process uses the index file, on the
    /// contents currently on disk. Without this, two processes would overwrite each other's files.
    /// </summary>
    private T Locked<T>(Func<T> action)
    {
        bool held;
        try { held = _mutex.WaitOne(TimeSpan.FromSeconds(15)); }
        catch (AbandonedMutexException) { held = true; }
        if (!held) throw new VectorStoreException("The knowledge base is in use by another Kairo process. Nothing was changed.");
        try
        {
            ReloadIfChanged();
            return action();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            _loadedVersion = default; // memory may be ahead of the file, so read it again next time
            throw new VectorStoreException($"The local index file could not be used: {ex.Message}", ex);
        }
        finally { _mutex.ReleaseMutex(); }
    }

    public VectorStoreHealth GetHealth() => new(
        BackendName, false, "fallback", Vector.IsHardwareAccelerated ? $"SIMD-{Vector<float>.Count}x" : "Scalar",
        Environment.MachineName, true, ChunkCount, ListSources().Count,
        _reason ?? "Fallback active (install epzero for C++20 HNSW + WAL)", "DPAPI, current Windows user");

    public IReadOnlyList<RagSourceInfo> ListSources() => Locked(() =>
        _chunks.GroupBy(c => c.SourceFile, StringComparer.OrdinalIgnoreCase)
               .Select(g =>
               {
                   var first = g.First();
                   return new RagSourceInfo(first.SourceFile, first.SourcePath, first.SourceType, first.Sha256, g.Count(), first.IndexedUtc);
               })
               .OrderBy(s => s.SourceFile, StringComparer.OrdinalIgnoreCase)
               .ToList());

    public (int Added, double ElapsedMs) UpsertSource(
        string sourceFile, string sourcePath, string sourceType, string sha256, IReadOnlyList<RagChunkPayload> chunks) => Locked(() =>
    {
        var sw = Stopwatch.StartNew();
        _chunks.RemoveAll(c => c.SourceFile.Equals(sourceFile, StringComparison.OrdinalIgnoreCase));
        string now = DateTimeOffset.UtcNow.ToString("O");
        foreach (var ch in chunks)
            _chunks.Add(new StoredChunk(sourceFile, sourcePath, sourceType, sha256, ch.ChunkIndex, ch.Text, ch.Embedding, now));
        Save();
        sw.Stop();
        return (chunks.Count, Math.Round(sw.Elapsed.TotalMilliseconds, 2));
    });

    public (IReadOnlyList<RagSearchHit> Hits, double ElapsedMs, string EffectiveMode) Search(
        float[]? queryEmbedding, string queryText, int topK = 4, string mode = "hybrid", string? sourceTypeFilter = null)
        => Locked(() => SearchCore(queryEmbedding, queryText, topK, mode, sourceTypeFilter));

    private (IReadOnlyList<RagSearchHit> Hits, double ElapsedMs, string EffectiveMode) SearchCore(
        float[]? queryEmbedding, string queryText, int topK, string mode, string? sourceTypeFilter)
    {
        var sw = Stopwatch.StartNew();
        var pool = string.IsNullOrWhiteSpace(sourceTypeFilter)
            ? _chunks
            : _chunks.Where(c => c.SourceType.Equals(sourceTypeFilter, StringComparison.OrdinalIgnoreCase)).ToList();

        if (pool.Count == 0) return ([], 0, mode);

        var denseRanked = queryEmbedding is { Length: > 0 }
            ? pool.Select((c, i) => (Index: i, Sim: SimdDot(queryEmbedding, c.Embedding)))
                  .OrderByDescending(x => x.Sim).ToList()
            : [];

        var qTerms = Tokenize(queryText);
        var bm25Ranked = qTerms.Count > 0
            ? pool.Select((c, i) => (Index: i, Score: Bm25Lite(qTerms, c.Text)))
                  .Where(x => x.Score > 0)
                  .OrderByDescending(x => x.Score).ToList()
            : [];

        var rrf = new Dictionary<int, double>();
        var denseMap = denseRanked.ToDictionary(x => x.Index, x => x.Sim);

        if (mode is "dense" or "hybrid")
        {
            for (int r = 0; r < denseRanked.Count; r++)
                rrf[denseRanked[r].Index] = rrf.GetValueOrDefault(denseRanked[r].Index) + 1.0 / (60.0 + r + 1);
        }
        if (mode is "keyword" or "hybrid")
        {
            for (int r = 0; r < bm25Ranked.Count; r++)
                rrf[bm25Ranked[r].Index] = rrf.GetValueOrDefault(bm25Ranked[r].Index) + 1.0 / (60.0 + r + 1);
        }

        var hits = rrf.OrderByDescending(kv => kv.Value)
            .Take(topK)
            .Select(kv =>
            {
                var c = pool[kv.Key];
                return new RagSearchHit(c.SourceFile, c.ChunkIndex, c.Text, Math.Round(denseMap.GetValueOrDefault(kv.Key), 4), Math.Round(kv.Value, 5), c.SourceType);
            })
            .ToList();

        sw.Stop();
        return (hits, Math.Round(sw.Elapsed.TotalMilliseconds, 2), mode);
    }

    public int RemoveSource(string sourceFile) => Locked(() =>
    {
        int removed = _chunks.RemoveAll(c => c.SourceFile.Equals(sourceFile, StringComparison.OrdinalIgnoreCase));
        if (removed > 0) Save();
        return removed;
    });

    public double MaintainAndCheckpoint() => 0; // every change is already written to disk

    public void Clear() => Locked(() =>
    {
        _chunks.Clear();
        if (File.Exists(_indexPath)) File.Delete(_indexPath);
        if (File.Exists(_legacyPlaintextPath)) File.Delete(_legacyPlaintextPath);
        _loadedVersion = default;
        return 0;
    });

    public void Dispose() => _mutex.Dispose();

    private static double SimdDot(float[] a, float[] b)
    {
        int n = Math.Min(a.Length, b.Length);
        int width = Vector<float>.Count;
        int i = 0;
        var vSum = Vector<float>.Zero;
        for (; i <= n - width; i += width)
        {
            vSum += new Vector<float>(a, i) * new Vector<float>(b, i);
        }
        float sum = Vector.Dot(vSum, Vector<float>.One);
        for (; i < n; i++) sum += a[i] * b[i];
        return sum;
    }

    private static HashSet<string> Tokenize(string text) =>
        text.ToLowerInvariant()
            .Split([' ', '\t', '\r', '\n', ',', '.', ';', ':', '(', ')', '[', ']', '{', '}', '/', '\\', '"', '\''],
                StringSplitOptions.RemoveEmptyEntries)
            .Where(t => t.Length >= 2)
            .ToHashSet();

    private static double Bm25Lite(HashSet<string> queryTerms, string doc)
    {
        string lower = doc.ToLowerInvariant();
        double score = 0;
        foreach (string t in queryTerms)
            if (lower.Contains(t, StringComparison.Ordinal)) score += 1.0;
        return score / Math.Sqrt(Math.Max(1, doc.Length / 100.0));
    }

    private void Save()
    {
        WriteEncryptedChunks(_indexPath, _chunks);
        _loadedVersion = CurrentVersion();
    }

    private (DateTime, long) CurrentVersion()
    {
        var info = new FileInfo(_indexPath);
        return info.Exists ? (info.LastWriteTimeUtc, info.Length) : default;
    }

    private void ReloadIfChanged()
    {
        MigrateLegacyPlaintextLocked();

        var version = CurrentVersion();
        if (version == _loadedVersion) return;
        _chunks.Clear();
        if (File.Exists(_indexPath))
        {
            try
            {
                _chunks.AddRange(ReadEncryptedChunks(_indexPath));
            }
            catch (Exception ex) when (ex is CryptographicException or JsonException)
            {
                // Keep the unreadable file for recovery instead of overwriting it with an empty index.
                ArchiveCorruptFile(_indexPath);
                version = default;
            }
        }
        _loadedVersion = version;
    }

    // One-way migration from legacy plaintext rag_index_fallback.json to DPAPI-encrypted rag_index_fallback.dat.
    // The plaintext file is removed only after encrypted write + readback verification succeed.
    private void MigrateLegacyPlaintextLocked()
    {
        if (!File.Exists(_legacyPlaintextPath)) return;

        List<StoredChunk> legacy;
        try
        {
            legacy = JsonSerializer.Deserialize<List<StoredChunk>>(File.ReadAllText(_legacyPlaintextPath, Encoding.UTF8)) ?? [];
        }
        catch (JsonException)
        {
            ArchiveCorruptFile(_legacyPlaintextPath);
            return;
        }

        List<StoredChunk> existing = [];
        if (File.Exists(_indexPath))
        {
            try
            {
                existing = ReadEncryptedChunks(_indexPath);
            }
            catch (Exception ex) when (ex is CryptographicException or JsonException)
            {
                ArchiveCorruptFile(_indexPath);
            }
        }

        var merged = new List<StoredChunk>(existing);
        var seen = new HashSet<(string SourceFile, int ChunkIndex)>(
            existing.Select(c => (c.SourceFile.ToUpperInvariant(), c.ChunkIndex)));
        foreach (var ch in legacy)
        {
            if (seen.Add((ch.SourceFile.ToUpperInvariant(), ch.ChunkIndex)))
                merged.Add(ch);
        }

        WriteEncryptedChunks(_indexPath, merged);
        if (ReadEncryptedChunks(_indexPath).Count == merged.Count)
            File.Delete(_legacyPlaintextPath);
        _loadedVersion = default;
    }

    private static List<StoredChunk> ReadEncryptedChunks(string path)
    {
        byte[] plaintext = Unprotect(File.ReadAllBytes(path));
        return JsonSerializer.Deserialize<List<StoredChunk>>(plaintext) ?? [];
    }

    private static void WriteEncryptedChunks(string path, List<StoredChunk> chunks)
    {
        string tmp = $"{path}.{Environment.ProcessId}.{Environment.CurrentManagedThreadId}.tmp";
        byte[] plaintext = JsonSerializer.SerializeToUtf8Bytes(chunks);
        File.WriteAllBytes(tmp, Protect(plaintext));
        File.Move(tmp, path, overwrite: true);
    }

    private static void ArchiveCorruptFile(string path)
    {
        if (!File.Exists(path)) return;
        string dest = $"{path}.corrupt-{DateTime.UtcNow:yyyyMMddHHmmss}";
        if (File.Exists(dest))
            dest = $"{path}.corrupt-{DateTime.UtcNow:yyyyMMddHHmmssfff}-{Guid.NewGuid().ToString("N")[..4]}";
        File.Move(path, dest, overwrite: true);
    }

    private static byte[] Protect(byte[] data) => OperatingSystem.IsWindows()
        ? ProtectedData.Protect(data, DpapiEntropy, DataProtectionScope.CurrentUser)
        : throw new PlatformNotSupportedException("Fallback RAG index encryption needs Windows DPAPI.");

    private static byte[] Unprotect(byte[] data) => OperatingSystem.IsWindows()
        ? ProtectedData.Unprotect(data, DpapiEntropy, DataProtectionScope.CurrentUser)
        : throw new PlatformNotSupportedException("Fallback RAG index encryption needs Windows DPAPI.");
}
