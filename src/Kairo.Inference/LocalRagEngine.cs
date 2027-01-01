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

        using var lease = _catalog.AcquireSession("multilingual-e5-small-uint8", preferDirectMl: false);
        var session = lease.Session;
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
    private readonly Dictionary<string, object> _pending = new(StringComparer.OrdinalIgnoreCase);
    private readonly object _sync = new();
    private bool _disposed;
    private static readonly HashSet<string> ExcludedFolders = new(StringComparer.OrdinalIgnoreCase)
        { "bin", "obj", ".git", "node_modules" };

    public string BackendName => _store.BackendName;
    public bool IsEpzeroActive => _store.IsEpzeroActive;
    public int IndexedChunkCount { get { lock (_sync) return _disposed ? 0 : _store.ChunkCount; } }
    public IReadOnlyList<string> IndexedFiles { get { lock (_sync) return _disposed ? [] : _store.ListSources().Select(s => s.SourceFile).ToList(); } }
    public IReadOnlyList<string> WatchedFolders { get { lock (_sync) return _watchedFolders.ToList(); } }
    public bool EmbedderAvailable => _embedder.IsAvailable;
    public event Action<string>? OnAutoReindexed;

    public LocalRagEngine(OnnxEmbeddingEngine embedder, IVectorStore store)
    {
        _embedder = embedder;
        _store = store ?? throw new ArgumentNullException(nameof(store));
    }

    public LocalRagEngine(OnnxEmbeddingEngine embedder, string? storageDir = null, bool preferEpzero = true)
    {
        _embedder = embedder;
        string dir = storageDir ?? KairoPaths.DataDirectory;
        Directory.CreateDirectory(dir);

        _store = preferEpzero ? OpenPreferredStore(dir) : new InMemorySimdVectorStore(dir);
    }

    // Keep populated libraries on their original backend. Installing a DLL must
    // neither hide existing sources nor export DPAPI-protected chunks to plaintext.
    private static IVectorStore OpenPreferredStore(string dir)
    {
        string workerDir = Path.Combine(dir, "epzero_store");
        bool hadWorker = File.Exists(Path.Combine(workerDir, "_kairo_sources.json")) ||
                         Directory.Exists(Path.Combine(workerDir, "collection"));
        bool hadFallback = File.Exists(Path.Combine(dir, "rag_index_fallback.dat")) ||
                           File.Exists(Path.Combine(dir, "rag_index_fallback.json"));
        string imported = Path.Combine(dir, "epzero_native_import");
        bool migrated = Directory.Exists(imported);
        string nativeDir = migrated ? imported : Path.Combine(dir, "epzero_native_store");
        var native = NativeLibrarySessions.Open(nativeDir);
        EpzeroVectorStore? worker = null;
        InMemorySimdVectorStore? fallback = null;
        IVectorStore? selected = null;
        try
        {
            if (native.IsBusy || native.RequiresRecovery || (migrated && !native.IsAvailable))
                throw new VectorStoreException(native.StartError ?? "The native library requires recovery.");
            if (native.IsAvailable && (migrated || native.ChunkCount > 0 || (!hadWorker && !hadFallback)))
                return selected = new NativeLibrarySessions(nativeDir);

            if (hadWorker || !native.IsAvailable)
            {
                worker = new EpzeroVectorStore(workerDir);
                if (worker.IsEpzeroActive && worker.ListSources().Count > 0)
                    return selected = worker;
            }
            string reason = hadWorker && worker?.IsEpzeroActive == false
                ? $"The existing Epzero library is unavailable ({worker.StartError}). Restore the Python worker to search those documents."
                : hadFallback ? "Using the existing DPAPI-protected library."
                : $"Epzero could not start ({worker?.StartError}). Using the built-in store.";
            if (hadFallback)
            {
                fallback = new InMemorySimdVectorStore(dir, reason);
                if (fallback.ChunkCount > 0) return selected = fallback;
            }
            // An absent Python runtime must not stop the whole application. Keep
            // temporary writes in the protected fallback so the worker library
            // remains preferred when its dependencies are restored.
            if (hadWorker && worker?.IsEpzeroActive == false)
                return selected = fallback ?? new InMemorySimdVectorStore(dir, reason);
            if (native.IsAvailable) return selected = new NativeLibrarySessions(nativeDir);
            if (worker?.IsEpzeroActive == true) return selected = worker;
            return selected = fallback ?? new InMemorySimdVectorStore(dir, reason);
        }
        finally
        {
            native.Dispose();
            if (selected != worker) worker?.Dispose();
            if (selected != fallback) fallback?.Dispose();
        }
    }

    public int MigrateDocumentsToNative(string directory)
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_store is NativeLibrarySessions or NativeEpzeroVectorStore || !_embedder.IsAvailable)
                throw new VectorStoreException("Select a legacy library with the local embedding model installed.");
            return ReindexDocuments(_store, directory, text => BuildChunkPayloads(SplitIntoChunks(text, 650, 100)));
        }
    }

    internal static int ReindexDocuments(IVectorStore legacy, string directory,
        Func<string, List<RagChunkPayload>> embed, int dimension = 384)
    {
        string published = Path.Combine(directory, "epzero_native_import");
        string staging = published + ".staging";
        var sources = legacy.ListSources().OrderBy(s => s.SourceFile, StringComparer.OrdinalIgnoreCase).ToArray();
        if (sources.Length == 0 || Directory.Exists(published))
            throw new VectorStoreException("Migration needs a populated legacy library and no previous import.");
        if (sources.Any(s => s.SourceType != "doc" || !Path.IsPathFullyQualified(s.SourcePath)))
            throw new VectorStoreException("Only documents with original absolute paths can be migrated. The legacy library is unchanged.");
        using (var target = NativeLibrarySessions.Open(staging, dimension))
        {
            if (!target.IsAvailable) throw new VectorStoreException(target.StartError ?? "Cannot stage migration.");
            var prior = target.ListSources().ToDictionary(s => s.SourceFile, StringComparer.OrdinalIgnoreCase);
            foreach (var src in sources)
            {
                string? text = ExtractFileText(src.SourcePath);
                if (string.IsNullOrWhiteSpace(text) || !ComputeSha256(text).Equals(src.Sha256, StringComparison.OrdinalIgnoreCase))
                    throw new VectorStoreException($"Missing or changed original file for {src.SourceFile}. Migration stopped.");
                if (prior.TryGetValue(src.SourceFile, out var saved) && saved.Sha256 == src.Sha256 &&
                    saved.SourcePath == src.SourcePath && saved.ChunkCount == src.ChunkCount) continue;
                var chunks = embed(text);
                if (chunks.Count == 0 || chunks.Count != src.ChunkCount)
                    throw new VectorStoreException($"Chunk count mismatch for {src.SourceFile}.");
                target.UpsertSource(src.SourceFile, src.SourcePath, src.SourceType, src.Sha256, chunks);
            }
            foreach (var stale in prior.Keys.Except(sources.Select(s => s.SourceFile), StringComparer.OrdinalIgnoreCase))
                target.RemoveSource(stale);
            target.MaintainAndCheckpoint();
        }
        using (var verify = NativeLibrarySessions.Open(staging, dimension))
        {
            var actual = verify.ListSources();
            if (actual.Count != sources.Length || verify.ChunkCount != sources.Sum(s => s.ChunkCount) ||
                !sources.SequenceEqual(legacy.ListSources().OrderBy(s => s.SourceFile, StringComparer.OrdinalIgnoreCase)) ||
                !sources.All(src => actual.Any(a => a.SourceFile == src.SourceFile && a.Sha256 == src.Sha256 &&
                    a.ChunkCount == src.ChunkCount && a.SourcePath == src.SourcePath)))
                throw new VectorStoreException("Migration verification failed. The legacy library remains active.");
        }
        Directory.Move(staging, published);
        return sources.Length;
    }

    public VectorStoreHealth GetStoreHealth()
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _store.GetHealth();
        }
    }

    public IReadOnlyList<RagSourceInfo> ListSources()
    {
        lock (_sync) return _disposed ? [] : _store.ListSources();
    }

    public int RemoveSource(string sourceFile)
    {
        lock (_sync) return _disposed ? 0 : _store.RemoveSource(sourceFile);
    }

    public double MaintainAndCheckpoint()
    {
        lock (_sync) return _disposed ? 0 : _store.MaintainAndCheckpoint();
    }

    public (int FilesAdded, int ChunksAdded, double ElapsedMs) IngestPaths(IEnumerable<string> paths, int maxFiles = 40)
    {
        var (added, _, chunks, ms) = IngestPathsDetailed(paths, maxFiles);
        return (added, chunks, ms);
    }

    public (int FilesAdded, int FilesSkippedUnchanged, int ChunksAdded, double ElapsedMs) IngestPathsDetailed(
        IEnumerable<string> paths, int maxFiles = 40)
    {
        var (added, skipped, chunks, ms, _) = IngestPage(paths, 0, maxFiles);
        return (added, skipped, chunks, ms);
    }

    public (int FilesAdded, int FilesSkippedUnchanged, int ChunksAdded, double ElapsedMs, int? NextOffset)
        IngestPage(IEnumerable<string> paths, int offset, int maxFiles = 40)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(offset);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxFiles);
        lock (_sync)
        {
            if (_disposed) return (0, 0, 0, 0, null);
            var sw = Stopwatch.StartNew();
            IEnumerable<string> Candidates()
            {
                foreach (string p in paths)
                {
                    if (File.Exists(p)) yield return p;
                    else if (Directory.Exists(p))
                    {
                        WatchFolder(p);
                        foreach (string file in EnumerateDocuments(p)) yield return file;
                    }
                }
            }

            // Advance by candidates examined, including unchanged or unreadable files.
            using var candidates = Candidates().Skip(offset).GetEnumerator();
            var files = new List<string>();
            while (files.Count < maxFiles && candidates.MoveNext()) files.Add(candidates.Current);
            int? nextOffset = candidates.MoveNext() ? checked(offset + files.Count) : null;

            int filesAdded = 0, filesSkipped = 0, chunksAdded = 0;
            foreach (string file in files)
            {
                string? content = ExtractFileText(file);
                if (string.IsNullOrWhiteSpace(content)) continue;

                string fullPath = Path.GetFullPath(file);
                string hash = ComputeSha256(content);
                var pieces = SplitIntoChunks(content, chunkSize: 650, overlap: 100);
                // Read the list again for every file: earlier files in this batch, and other Kairo
                // processes, may have claimed names in the meantime.
                var sources = _store.ListSources();
                string key = ResolveSourceKey(sources, fullPath, "doc", hash);
                var current = sources.FirstOrDefault(s => s.SourceFile.Equals(key, StringComparison.OrdinalIgnoreCase));
                if (current != null && SamePath(current.SourcePath, fullPath) &&
                    current.Sha256.Equals(hash, StringComparison.OrdinalIgnoreCase) && current.ChunkCount == pieces.Count)
                {
                    filesSkipped++;
                    continue;
                }

                var payloads = BuildChunkPayloads(pieces);
                if (payloads.Count == 0) continue;

                var (added, _) = _store.UpsertSource(key, fullPath, "doc", hash, payloads);
                if (added > 0)
                {
                    filesAdded++;
                    chunksAdded += added;
                }
            }

            sw.Stop();
            return (filesAdded, filesSkipped, chunksAdded, Math.Round(sw.Elapsed.TotalMilliseconds, 1), nextOffset);
        }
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

        lock (_sync)
        {
            if (_disposed) return (0, 0);
            var sw = Stopwatch.StartNew();
            string safeName = string.IsNullOrWhiteSpace(meetingTitle)
                ? $"meeting-{DateTime.Now:yyyyMMdd-HHmm}.md"
                : meetingTitle;
            string hash = ComputeSha256(transcriptText);
            var payloads = BuildChunkPayloads(SplitIntoChunks(transcriptText, chunkSize: 650, overlap: 100));
            if (payloads.Count == 0) return (0, 0);

            string key = ResolveSourceKey(_store.ListSources(), safeName, "meeting", hash);
            var (added, _) = _store.UpsertSource(key, safeName, "meeting", hash, payloads);
            sw.Stop();
            return (added, Math.Round(sw.Elapsed.TotalMilliseconds, 1));
        }
    }

    private static bool IsDocument(string path) =>
        Path.GetExtension(path).Equals(".pdf", StringComparison.OrdinalIgnoreCase) ||
        SupportedTextExts.Contains(Path.GetExtension(path));

    private static IEnumerable<string> EnumerateDocuments(string folder)
    {
        var options = new EnumerationOptions { AttributesToSkip = FileAttributes.ReparsePoint, IgnoreInaccessible = true };
        foreach (var file in Directory.EnumerateFiles(folder, "*", options).Order(StringComparer.Ordinal))
            if (IsDocument(file)) yield return file;
        foreach (var subdir in Directory.EnumerateDirectories(folder, "*", options).Order(StringComparer.Ordinal))
            if (!ExcludedFolders.Contains(Path.GetFileName(subdir)))
                foreach (var file in EnumerateDocuments(subdir)) yield return file;
    }

    public void WatchFolder(string folderPath)
    {
        if (!Directory.Exists(folderPath)) return;
        string full = Path.GetFullPath(folderPath);
        string? errorMessage = null;

        lock (_sync)
        {
            if (_disposed) return;
            if (!_watchedFolders.Add(full)) return;
            FileSystemWatcher? watcher = null;

            try
            {
                watcher = new FileSystemWatcher(full)
                {
                    IncludeSubdirectories = true,
                    NotifyFilter = NotifyFilters.LastWrite | NotifyFilters.FileName | NotifyFilters.Size
                };
                FileSystemEventHandler handler = (_, e) =>
                {
                    if (!IsDocument(e.FullPath)) return;
                    var relative = Path.GetRelativePath(full, e.FullPath);
                    if (relative.Split(Path.DirectorySeparatorChar).Any(ExcludedFolders.Contains)) return;
                    _ = ReindexAfterSaveAsync(e.FullPath);
                };
                watcher.Changed += handler;
                watcher.Created += handler;
                watcher.Renamed += (_, e) => handler(watcher, e);
                watcher.Error += (_, e) =>
                {
                    string err = e.GetException()?.Message ?? "unknown watcher error";
                    OnAutoReindexed?.Invoke($"Folder watcher error for {full}: {err}");
                };
                watcher.EnableRaisingEvents = true;
                _watchers.Add(watcher);
            }
            catch (Exception ex)
            {
                watcher?.Dispose();
                _watchedFolders.Remove(full);
                errorMessage = $"Could not watch {full}: {ex.Message}";
            }
        }

        if (errorMessage != null)
            OnAutoReindexed?.Invoke(errorMessage);
    }

    private async Task ReindexAfterSaveAsync(string path)
    {
        var ticket = new object();
        lock (_pending)
        {
            if (_disposed) return;
            _pending[path] = ticket;
        }
        await Task.Delay(350).ConfigureAwait(false);
        string? message = null;
        lock (_sync)
        {
            lock (_pending)
            {
                if (_disposed) return;
                if (!_pending.TryGetValue(path, out var latest) || latest != ticket) return;
                _pending.Remove(path);
            }
            if (!File.Exists(path)) return;
            try
            {
                var (added, _, chunks, _) = IngestPathsDetailed([path], maxFiles: 1);
                if (added > 0) message = $"Auto-reindexed {Path.GetFileName(path)} ({chunks} chunks)";
            }
            catch (Exception ex)
            {
                message = $"Could not reindex {Path.GetFileName(path)}: {ex.Message}";
            }
        }
        if (message != null) OnAutoReindexed?.Invoke(message);
    }

    public (IReadOnlyList<RagSearchHit> Hits, double SearchMs) Query(
        string question, int topK = 3, double minSimilarity = 0.815, string mode = "hybrid", string? sourceTypeFilter = null)
    {
        if (!_embedder.IsAvailable || string.IsNullOrWhiteSpace(question))
            return ([], 0);

        lock (_sync)
        {
            // A native search already checks its live count under the session lease.
            if (_disposed || (_store is not NativeLibrarySessions && _store.ChunkCount == 0))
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
    }

    public void Clear()
    {
        lock (_sync)
        {
            if (!_disposed) _store.Clear();
        }
    }

    private List<RagChunkPayload> BuildChunkPayloads(IEnumerable<string> pieces)
    {
        var payloads = new List<RagChunkPayload>();
        int idx = 0;
        foreach (string piece in pieces)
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

    internal static string? ExtractFileText(string path)
    {
        string ext = Path.GetExtension(path);
        if (!ext.Equals(".pdf", StringComparison.OrdinalIgnoreCase) && !SupportedTextExts.Contains(ext))
            return null;

        for (int attempt = 0; attempt < 4; attempt++)
        {
            try
            {
                using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                if (ext.Equals(".pdf", StringComparison.OrdinalIgnoreCase))
                {
                    var sb = new StringBuilder();
                    using var doc = PdfDocument.Open(fs);
                    foreach (var page in doc.GetPages())
                    {
                        sb.AppendLine(page.Text);
                        if (sb.Length > 40000) break;
                    }
                    return sb.ToString(0, Math.Min(sb.Length, 40000));
                }

                using var reader = new StreamReader(fs, Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
                var buffer = new char[40000];
                return new string(buffer, 0, reader.ReadBlock(buffer, 0, buffer.Length));
            }
            catch (IOException) when (attempt < 3)
            {
                Thread.Sleep(40 * (attempt + 1));
            }
            catch
            {
                return null;
            }
        }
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
        lock (_pending)
        {
            if (_disposed) return;
            _disposed = true;
            _pending.Clear();
        }
        lock (_sync)
        {
            foreach (var w in _watchers)
            {
                try { w.EnableRaisingEvents = false; w.Dispose(); } catch { }
            }
            _watchers.Clear();
            _watchedFolders.Clear();
            _store.Dispose();
        }
    }
}
