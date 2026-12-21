using System.Diagnostics;
using System.Numerics;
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
    private readonly object _rpcLock = new();
    private Process? _proc;
    private StreamWriter? _stdin;
    private StreamReader? _stdout;
    private bool _available;
    private string _simd = "unknown";
    private string _version = "unknown";
    private int _cachedChunkCount;

    public string BackendName => _available
        ? $"Epzero {_version} C++20 ({_simd.ToUpperInvariant()} HNSW + BM25 + WAL)"
        : "Epzero (Unavailable)";
    public bool IsEpzeroActive => _available;
    public int ChunkCount => _cachedChunkCount;

    public EpzeroVectorStore(string storeDir, string? workerScriptPath = null, int dim = 384)
    {
        _storeDir = storeDir;
        _dim = dim;
        _workerScript = workerScriptPath ?? LocateWorkerScript();
        TryStartWorker();
    }

    public static string LocateWorkerScript()
    {
        var candidates = new[]
        {
            Path.Combine(AppContext.BaseDirectory, "python", "epzero_worker.py"),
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
        if (!File.Exists(_workerScript)) return false;

        lock (_rpcLock)
        {
            StopWorkerUnsafe();
            try
            {
                var psi = new ProcessStartInfo("python", $"\"{_workerScript}\" \"{_storeDir}\" {_dim}")
                {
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

                var readTask = _stdout.ReadLineAsync();
                if (!readTask.Wait(TimeSpan.FromSeconds(8)) || string.IsNullOrWhiteSpace(readTask.Result))
                {
                    StopWorkerUnsafe();
                    return false;
                }

                using var doc = JsonDocument.Parse(readTask.Result);
                if (doc.RootElement.TryGetProperty("ready", out var r) && r.GetBoolean())
                {
                    _available = true;
                    _version = doc.RootElement.TryGetProperty("version", out var v) ? v.GetString() ?? "1.4.0" : "1.4.0";
                    _simd = doc.RootElement.TryGetProperty("simd", out var s) ? s.GetString() ?? "avx2" : "avx2";
                    RefreshCountUnsafe();
                    return true;
                }
            }
            catch
            {
                StopWorkerUnsafe();
            }
            return false;
        }
    }

    private JsonDocument? CallRpc(object payload)
    {
        lock (_rpcLock)
        {
            if (!_available || _proc == null || _proc.HasExited)
            {
                if (!TryStartWorker()) return null;
            }
            try
            {
                string json = JsonSerializer.Serialize(payload);
                _stdin!.WriteLine(json);
                _stdin.Flush();
                string? line = _stdout!.ReadLine();
                if (string.IsNullOrWhiteSpace(line))
                {
                    _available = false;
                    return null;
                }
                return JsonDocument.Parse(line);
            }
            catch
            {
                _available = false;
                return null;
            }
        }
    }

    private void RefreshCountUnsafe()
    {
        try
        {
            _stdin!.WriteLine("{\"op\":\"health\"}");
            _stdin.Flush();
            string? line = _stdout!.ReadLine();
            if (!string.IsNullOrWhiteSpace(line))
            {
                using var doc = JsonDocument.Parse(line);
                if (doc.RootElement.TryGetProperty("chunk_count", out var cc))
                    _cachedChunkCount = cc.GetInt32();
            }
        }
        catch { }
    }

    public VectorStoreHealth GetHealth()
    {
        using var doc = CallRpc(new { op = "health" });
        if (doc == null || !doc.RootElement.TryGetProperty("ok", out var ok) || !ok.GetBoolean())
        {
            return new VectorStoreHealth(BackendName, false, _version, _simd, "unavailable", false, _cachedChunkCount, 0, "Epzero worker offline");
        }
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
            advice);
    }

    public IReadOnlyList<RagSourceInfo> ListSources()
    {
        using var doc = CallRpc(new { op = "list_sources" });
        if (doc == null || !doc.RootElement.TryGetProperty("sources", out var arr)) return [];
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
        if (doc == null || !doc.RootElement.TryGetProperty("ok", out var ok) || !ok.GetBoolean())
            return (0, 0);

        int added = doc.RootElement.TryGetProperty("added", out var a) ? a.GetInt32() : 0;
        double ms = doc.RootElement.TryGetProperty("elapsed_ms", out var e) ? e.GetDouble() : 0;
        _ = GetHealth();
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
        if (doc == null || !doc.RootElement.TryGetProperty("hits", out var arr))
            return ([], 0, mode);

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
        int removed = doc != null && doc.RootElement.TryGetProperty("removed", out var r) ? r.GetInt32() : 0;
        _ = GetHealth();
        return removed;
    }

    public double MaintainAndCheckpoint()
    {
        using var doc = CallRpc(new { op = "maintain" });
        return doc != null && doc.RootElement.TryGetProperty("elapsed_ms", out var e) ? e.GetDouble() : 0;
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
                _proc.WaitForExit(1000);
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
/// used automatically if Python/Epzero is not installed on the target machine.
/// </summary>
public sealed class InMemorySimdVectorStore : IVectorStore
{
    private sealed record StoredChunk(string SourceFile, string SourcePath, string SourceType, string Sha256, int ChunkIndex, string Text, float[] Embedding, string IndexedUtc);

    private readonly string _indexPath;
    private readonly List<StoredChunk> _chunks = [];

    public string BackendName => $"Built-in SIMD Fallback (Vector<{Vector<float>.Count}f> + BM25 RRF)";
    public bool IsEpzeroActive => false;
    public int ChunkCount => _chunks.Count;

    public InMemorySimdVectorStore(string storageDir)
    {
        Directory.CreateDirectory(storageDir);
        _indexPath = Path.Combine(storageDir, "rag_index_fallback.json");
        Load();
    }

    public VectorStoreHealth GetHealth() => new(
        BackendName, false, "fallback", Vector.IsHardwareAccelerated ? $"SIMD-{Vector<float>.Count}x" : "Scalar",
        Environment.MachineName, true, _chunks.Count, ListSources().Count, "Fallback active (install epzero for C++20 HNSW + WAL)");

    public IReadOnlyList<RagSourceInfo> ListSources() =>
        _chunks.GroupBy(c => c.SourceFile, StringComparer.OrdinalIgnoreCase)
               .Select(g =>
               {
                   var first = g.First();
                   return new RagSourceInfo(first.SourceFile, first.SourcePath, first.SourceType, first.Sha256, g.Count(), first.IndexedUtc);
               })
               .OrderBy(s => s.SourceFile, StringComparer.OrdinalIgnoreCase)
               .ToList();

    public (int Added, double ElapsedMs) UpsertSource(
        string sourceFile, string sourcePath, string sourceType, string sha256, IReadOnlyList<RagChunkPayload> chunks)
    {
        var sw = Stopwatch.StartNew();
        _chunks.RemoveAll(c => c.SourceFile.Equals(sourceFile, StringComparison.OrdinalIgnoreCase));
        string now = DateTimeOffset.UtcNow.ToString("O");
        foreach (var ch in chunks)
            _chunks.Add(new StoredChunk(sourceFile, sourcePath, sourceType, sha256, ch.ChunkIndex, ch.Text, ch.Embedding, now));
        Save();
        sw.Stop();
        return (chunks.Count, Math.Round(sw.Elapsed.TotalMilliseconds, 2));
    }

    public (IReadOnlyList<RagSearchHit> Hits, double ElapsedMs, string EffectiveMode) Search(
        float[]? queryEmbedding, string queryText, int topK = 4, string mode = "hybrid", string? sourceTypeFilter = null)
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

    public int RemoveSource(string sourceFile)
    {
        int removed = _chunks.RemoveAll(c => c.SourceFile.Equals(sourceFile, StringComparison.OrdinalIgnoreCase));
        if (removed > 0) Save();
        return removed;
    }

    public double MaintainAndCheckpoint() { Save(); return 0.5; }

    public void Clear()
    {
        _chunks.Clear();
        try { if (File.Exists(_indexPath)) File.Delete(_indexPath); } catch { }
    }

    public void Dispose() { }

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
        try { File.WriteAllText(_indexPath, JsonSerializer.Serialize(_chunks)); } catch { }
    }

    private void Load()
    {
        try
        {
            if (File.Exists(_indexPath))
            {
                var loaded = JsonSerializer.Deserialize<List<StoredChunk>>(File.ReadAllText(_indexPath));
                if (loaded != null) _chunks.AddRange(loaded);
            }
        }
        catch { }
    }
}
