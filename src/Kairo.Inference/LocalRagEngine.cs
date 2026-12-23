using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Kairo.Core;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using UglyToad.PdfPig;

namespace Kairo.Inference;

/// <summary>
/// Pretrained Multilingual E5-Small (QUInt8 ONNX, 384-dim) producing English & Japanese
/// semantic embeddings 100% locally on-device.
/// </summary>
public sealed class OnnxEmbeddingEngine
{
    private readonly ModelCatalog _catalog;
    private readonly Dictionary<string, int> _vocab = new(StringComparer.Ordinal);
    private readonly int _bosId = 0;
    private readonly int _eosId = 2;
    private readonly int _unkId = 3;

    public bool IsAvailable => _vocab.Count > 1000 &&
                               _catalog.Manifest.Models.Any(m => m.Id == "multilingual-e5-small-uint8") &&
                               File.Exists(_catalog.ResolveFilePath("onnx/multilingual_e5_small_uint8.onnx"));

    public OnnxEmbeddingEngine(ModelCatalog catalog)
    {
        _catalog = catalog;
        string vocabPath = _catalog.ResolveFilePath("onnx/me5_vocab.json");
        if (File.Exists(vocabPath))
        {
            try
            {
                var map = JsonSerializer.Deserialize<Dictionary<string, int>>(File.ReadAllText(vocabPath, Encoding.UTF8));
                if (map != null)
                {
                    foreach (var kv in map) _vocab[kv.Key] = kv.Value;
                }
                if (_vocab.TryGetValue("<s>", out int b)) _bosId = b;
                if (_vocab.TryGetValue("</s>", out int e)) _eosId = e;
                if (_vocab.TryGetValue("<unk>", out int u)) _unkId = u;
            }
            catch { }
        }
    }

    public (float[] Embedding, double LatencyMs) Embed(string text, bool isQuery = false, int maxTokens = 192)
    {
        if (!IsAvailable || string.IsNullOrWhiteSpace(text))
            return (Array.Empty<float>(), 0);

        string prefixed = (isQuery ? "query: " : "passage: ") + text.Trim();
        long[] ids = SentencePieceEncode(prefixed, maxTokens);
        int len = ids.Length;
        long[] mask = Enumerable.Repeat(1L, len).ToArray();

        var (session, _) = _catalog.GetOrCreateSession("multilingual-e5-small-uint8", preferDirectMl: false);
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", new DenseTensor<long>(ids, [1, len])),
            NamedOnnxValue.CreateFromTensor("attention_mask", new DenseTensor<long>(mask, [1, len]))
        };
        if (session.InputMetadata.ContainsKey("token_type_ids"))
            inputs.Add(NamedOnnxValue.CreateFromTensor("token_type_ids", new DenseTensor<long>(new long[len], [1, len])));

        var sw = Stopwatch.StartNew();
        using var outputs = session.Run(inputs);
        sw.Stop();

        var hidden = outputs[0].AsEnumerable<float>().ToArray();
        int dim = Math.Max(1, hidden.Length / len);
        var pooled = new float[dim];
        for (int t = 0; t < len; t++)
        {
            int off = t * dim;
            for (int d = 0; d < dim; d++) pooled[d] += hidden[off + d];
        }
        double normSq = 0;
        for (int d = 0; d < dim; d++)
        {
            pooled[d] /= len;
            normSq += pooled[d] * pooled[d];
        }
        float norm = (float)(Math.Sqrt(normSq) + 1e-8);
        for (int d = 0; d < dim; d++) pooled[d] /= norm;

        return (pooled, Math.Round(sw.Elapsed.TotalMilliseconds, 2));
    }

    private long[] SentencePieceEncode(string text, int maxLen)
    {
        var ids = new List<long> { _bosId };
        string norm = "▁" + string.Join("▁", text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));

        int pos = 0;
        while (pos < norm.Length && ids.Count < maxLen - 1)
        {
            int maxSpan = Math.Min(16, norm.Length - pos);
            int matchedId = -1;
            int matchedLen = 1;
            for (int span = maxSpan; span >= 1; span--)
            {
                string piece = norm.Substring(pos, span);
                if (_vocab.TryGetValue(piece, out int id))
                {
                    matchedId = id;
                    matchedLen = span;
                    break;
                }
            }
            ids.Add(matchedId >= 0 ? matchedId : _unkId);
            pos += matchedLen;
        }
        ids.Add(_eosId);
        return ids.ToArray();
    }
}

/// <summary>
/// Local on-device Hybrid RAG Engine powered by:
///   - Multilingual E5-Small (384-dim EN/JA ONNX embeddings)
///   - Epzero C++20 Vector Store (AVX2/NEON HNSW + BM25 Hybrid RRF + Crash-Safe CRC32C WAL)
///     with automatic hardware-SIMD fallback when Python/Epzero is absent
///   - Incremental SHA-256 content hashing (skips unchanged files)
///   - Live FileSystemWatcher auto-sync for watched folders
///   - Multi-source support: documents/PDFs ("doc"), Meeting Copilot transcripts ("meeting"), snips ("snip")
/// </summary>
public sealed class LocalRagEngine : IDisposable
{
    private static readonly HashSet<string> SupportedTextExts = new(StringComparer.OrdinalIgnoreCase)
    {
        ".txt", ".md", ".cs", ".py", ".json", ".yaml", ".yml", ".xml", ".ts", ".js", ".cpp", ".h", ".ps1", ".csv", ".log"
    };

    private readonly OnnxEmbeddingEngine _embedder;
    private readonly IVectorStore _store;
    private readonly List<FileSystemWatcher> _watchers = [];
    private readonly HashSet<string> _watchedFolders = new(StringComparer.OrdinalIgnoreCase);

    public string BackendName => _store.BackendName;
    public bool IsEpzeroActive => _store.IsEpzeroActive;
    public int IndexedChunkCount => _store.ChunkCount;
    public IReadOnlyList<string> IndexedFiles => _store.ListSources().Select(s => s.SourceFile).ToList();
    public IReadOnlyList<string> WatchedFolders => _watchedFolders.ToList();
    public bool EmbedderAvailable => _embedder.IsAvailable;
    public event Action<string>? OnAutoReindexed;

    public LocalRagEngine(OnnxEmbeddingEngine embedder, string? storageDir = null, bool preferEpzero = true)
    {
        _embedder = embedder;
        string dir = storageDir ?? KairoPaths.DataDirectory;
        Directory.CreateDirectory(dir);

        IVectorStore? selected = null;
        string? fallbackReason = null;
        if (preferEpzero)
        {
            string epzeroDir = Path.Combine(dir, "epzero_store");
            var epz = new EpzeroVectorStore(epzeroDir);
            if (epz.IsEpzeroActive)
            {
                selected = epz;
            }
            else
            {
                fallbackReason = $"Epzero could not start ({epz.StartError}); using the built-in store.";
                if (File.Exists(Path.Combine(epzeroDir, "_kairo_sources.json")))
                    fallbackReason += " Documents indexed with Epzero are intact but not searchable until it starts.";
                epz.Dispose();
            }
        }
        _store = selected ?? new InMemorySimdVectorStore(dir, fallbackReason);
    }

    public VectorStoreHealth GetStoreHealth() => _store.GetHealth();
    public IReadOnlyList<RagSourceInfo> ListSources() => _store.ListSources();
    public int RemoveSource(string sourceFile) => _store.RemoveSource(sourceFile);
    public double MaintainAndCheckpoint() => _store.MaintainAndCheckpoint();

    public (int FilesAdded, int ChunksAdded, double ElapsedMs) IngestPaths(IEnumerable<string> paths, int maxFiles = 40)
    {
        var (added, _, chunks, ms) = IngestPathsDetailed(paths, maxFiles);
        return (added, chunks, ms);
    }

    public (int FilesAdded, int FilesSkippedUnchanged, int ChunksAdded, double ElapsedMs) IngestPathsDetailed(
        IEnumerable<string> paths, int maxFiles = 40)
    {
        var sw = Stopwatch.StartNew();
        var files = new List<string>();
        foreach (string p in paths)
        {
            if (File.Exists(p)) files.Add(p);
            else if (Directory.Exists(p))
            {
                WatchFolder(p);
                foreach (string f in Directory.EnumerateFiles(p, "*.*", SearchOption.AllDirectories))
                {
                    if (f.Contains("\\bin\\") || f.Contains("\\obj\\") || f.Contains("\\.git\\") || f.Contains("\\node_modules\\"))
                        continue;
                    string ext = Path.GetExtension(f);
                    if (ext.Equals(".pdf", StringComparison.OrdinalIgnoreCase) || SupportedTextExts.Contains(ext))
                        files.Add(f);
                    if (files.Count >= maxFiles) break;
                }
            }
        }

        int filesAdded = 0, filesSkipped = 0, chunksAdded = 0;
        foreach (string file in files.Take(maxFiles))
        {
            string? content = ExtractFileText(file);
            if (string.IsNullOrWhiteSpace(content)) continue;

            string fullPath = Path.GetFullPath(file);
            string hash = ComputeSha256(content);
            // Read the list again for every file: earlier files in this batch, and other Kairo
            // processes, may have claimed names in the meantime.
            var sources = _store.ListSources();
            string key = ResolveSourceKey(sources, fullPath, "doc", hash);
            var current = sources.FirstOrDefault(s => s.SourceFile.Equals(key, StringComparison.OrdinalIgnoreCase));
            if (current != null && SamePath(current.SourcePath, fullPath) &&
                current.Sha256.Equals(hash, StringComparison.OrdinalIgnoreCase))
            {
                filesSkipped++;
                continue;
            }

            var payloads = BuildChunkPayloads(content);
            if (payloads.Count == 0) continue;

            var (added, _) = _store.UpsertSource(key, fullPath, "doc", hash, payloads);
            if (added > 0)
            {
                filesAdded++;
                chunksAdded += added;
            }
        }

        sw.Stop();
        return (filesAdded, filesSkipped, chunksAdded, Math.Round(sw.Elapsed.TotalMilliseconds, 1));
    }

    /// <summary>
    /// Picks the name a document is stored and cited under. A file keeps its bare name while that is
    /// unique; a second <c>README.md</c> from another folder becomes <c>docs/README.md</c>, and so on,
    /// so neither replaces the other.
    /// </summary>
    public static string ResolveSourceKey(
        IReadOnlyList<RagSourceInfo> existing, string path, string sourceType, string sha256)
    {
        var known = existing.FirstOrDefault(s => s.SourceType == sourceType && SamePath(s.SourcePath, path));
        if (known != null) return known.SourceFile;

        string name = Path.GetFileName(path);
        var holder = Find(name);
        if (holder == null) return name;
        if (holder.SourceType == "doc" && sourceType == "doc")
        {
            // Entries written by older versions may hold a relative path, which cannot be compared.
            if (!Path.IsPathFullyQualified(holder.SourcePath)) return holder.SourceFile;
            // The same content at a new place, with nothing left at the old one: the file was moved.
            if (holder.Sha256.Equals(sha256, StringComparison.OrdinalIgnoreCase) && !File.Exists(holder.SourcePath))
                return holder.SourceFile;
        }

        string[] parts = path.Split(['\\', '/'], StringSplitOptions.RemoveEmptyEntries);
        for (int take = 2; take <= parts.Length; take++)
        {
            string candidate = string.Join('/', parts[^take..]);
            if (Find(candidate) == null) return candidate;
        }
        for (int n = 2; ; n++)
        {
            string candidate = $"{name} ({n})";
            if (Find(candidate) == null) return candidate;
        }

        RagSourceInfo? Find(string key) =>
            existing.FirstOrDefault(s => s.SourceFile.Equals(key, StringComparison.OrdinalIgnoreCase));
    }

    private static bool SamePath(string a, string b) =>
        a.Replace('/', '\\').Equals(b.Replace('/', '\\'), StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Indexes a Meeting Copilot transcript directly into the Epzero vector store under source_type="meeting"
    /// so past meetings become instantly searchable in Kairo via Hybrid HNSW + BM25.
    /// </summary>
    public (int ChunksAdded, double ElapsedMs) IngestMeetingTranscript(string meetingTitle, string transcriptText)
    {
        if (string.IsNullOrWhiteSpace(transcriptText) || !_embedder.IsAvailable)
            return (0, 0);

        var sw = Stopwatch.StartNew();
        string safeName = string.IsNullOrWhiteSpace(meetingTitle)
            ? $"meeting-{DateTime.Now:yyyyMMdd-HHmm}.md"
            : meetingTitle;
        string hash = ComputeSha256(transcriptText);
        var payloads = BuildChunkPayloads(transcriptText);
        if (payloads.Count == 0) return (0, 0);

        string key = ResolveSourceKey(_store.ListSources(), safeName, "meeting", hash);
        var (added, _) = _store.UpsertSource(key, safeName, "meeting", hash, payloads);
        sw.Stop();
        return (added, Math.Round(sw.Elapsed.TotalMilliseconds, 1));
    }

    public void WatchFolder(string folderPath)
    {
        if (!Directory.Exists(folderPath)) return;
        string full = Path.GetFullPath(folderPath);
        if (!_watchedFolders.Add(full)) return;

        try
        {
            var watcher = new FileSystemWatcher(full)
            {
                IncludeSubdirectories = true,
                NotifyFilter = NotifyFilters.LastWrite | NotifyFilters.FileName | NotifyFilters.Size,
                EnableRaisingEvents = true
            };
            FileSystemEventHandler handler = (_, e) =>
            {
                string ext = Path.GetExtension(e.FullPath);
                if (!ext.Equals(".pdf", StringComparison.OrdinalIgnoreCase) && !SupportedTextExts.Contains(ext))
                    return;
                if (e.FullPath.Contains("\\bin\\") || e.FullPath.Contains("\\obj\\") || e.FullPath.Contains("\\.git\\"))
                    return;

                Task.Run(async () =>
                {
                    await Task.Delay(350); // debounce rapid editor saves
                    try
                    {
                        var (added, _, chunks, _) = IngestPathsDetailed([e.FullPath], maxFiles: 1);
                        if (added > 0)
                            OnAutoReindexed?.Invoke($"Auto-reindexed {Path.GetFileName(e.FullPath)} ({chunks} chunks)");
                    }
                    catch (Exception ex)
                    {
                        OnAutoReindexed?.Invoke($"Could not reindex {Path.GetFileName(e.FullPath)}: {ex.Message}");
                    }
                });
            };
            watcher.Changed += handler;
            watcher.Created += handler;
            _watchers.Add(watcher);
        }
        catch { }
    }

    public (IReadOnlyList<RagSearchHit> Hits, double SearchMs) Query(
        string question, int topK = 3, double minSimilarity = 0.815, string mode = "hybrid", string? sourceTypeFilter = null)
    {
        if (_store.ChunkCount == 0 || !_embedder.IsAvailable || string.IsNullOrWhiteSpace(question))
            return ([], 0);

        var sw = Stopwatch.StartNew();
        var (qEmb, _) = _embedder.Embed(question, isQuery: true);
        if (qEmb.Length == 0) return ([], 0);

        var (rawHits, _, _) = _store.Search(qEmb, question, topK: Math.Max(topK * 2, 6), mode: mode, sourceTypeFilter: sourceTypeFilter);
        // Multilingual E5-Small embeddings are anisotropic (unrelated pairs ~0.74-0.80, matches >=0.815).
        // The gate removes most unrelated chunks, not all: with only a few documents indexed, unrelated
        // questions have been seen to score 0.81-0.83.
        var filtered = rawHits
            .Where(h => h.Similarity >= minSimilarity || (h.RrfScore >= 0.032 && h.Similarity >= 0.805))
            .Take(topK)
            .ToList();

        sw.Stop();
        return (filtered, Math.Round(sw.Elapsed.TotalMilliseconds, 2));
    }

    public void Clear() => _store.Clear();

    private List<RagChunkPayload> BuildChunkPayloads(string content)
    {
        var pieces = SplitIntoChunks(content, chunkSize: 650, overlap: 100);
        var payloads = new List<RagChunkPayload>();
        int idx = 0;
        foreach (string piece in pieces.Take(40))
        {
            var (emb, _) = _embedder.Embed(piece, isQuery: false);
            if (emb.Length == 0) continue;
            payloads.Add(new RagChunkPayload(idx++, piece, emb));
        }
        return payloads;
    }

    private static string ComputeSha256(string content)
    {
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(content));
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    private static string? ExtractFileText(string path)
    {
        try
        {
            string ext = Path.GetExtension(path);
            if (ext.Equals(".pdf", StringComparison.OrdinalIgnoreCase))
            {
                var sb = new StringBuilder();
                using var doc = PdfDocument.Open(path);
                foreach (var page in doc.GetPages())
                {
                    sb.AppendLine(page.Text);
                    if (sb.Length > 40000) break;
                }
                return sb.ToString();
            }
            if (SupportedTextExts.Contains(ext))
            {
                string text = File.ReadAllText(path, Encoding.UTF8);
                return text.Length > 40000 ? text[..40000] : text;
            }
        }
        catch { }
        return null;
    }

    private static List<string> SplitIntoChunks(string text, int chunkSize, int overlap)
    {
        text = text.Replace("\r\n", "\n").Trim();
        var chunks = new List<string>();
        int start = 0;
        while (start < text.Length)
        {
            int len = Math.Min(chunkSize, text.Length - start);
            string slice = text.Substring(start, len).Trim();
            if (slice.Length >= 30) chunks.Add(slice);
            if (start + len >= text.Length) break;
            start += Math.Max(1, chunkSize - overlap);
        }
        return chunks;
    }

    public void Dispose()
    {
        foreach (var w in _watchers)
        {
            try { w.EnableRaisingEvents = false; w.Dispose(); } catch { }
        }
        _watchers.Clear();
        _store.Dispose();
    }
}
