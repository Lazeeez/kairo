using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Kairo.Core;

namespace Kairo.Inference;

/// <summary>
/// Tier-1 in-process native C++20 Epzero vector store backed directly by <c>epzero_c.dll</c>
/// via <see cref="NativeLibrary.TryLoad(string, out IntPtr)"/> and C ABI function delegates
/// (zero Python subprocess, AVX2/NEON HNSW + Okapi BM25 + RRF + CRC32C WAL).
/// </summary>
public sealed class NativeEpzeroVectorStore : IVectorStore
{
    private const int EpzeroOk = 0;
    private const int EpzeroMetricCosine = 2;
    private const int EpzeroSyncAlways = 0;
    private const uint SearchEf = 2048;
    private const nuint DefaultMaxElements = 65536;
    private const uint DefaultM = 16;
    private const uint DefaultEfConstruction = 200;

    private sealed class SourceRecord
    {
        public string SourceFile { get; set; } = "";
        public string SourcePath { get; set; } = "";
        public string SourceType { get; set; } = "doc";
        public string Sha256 { get; set; } = "";
        public string IndexedUtc { get; set; } = "";
        public HashSet<ulong> Labels { get; } = [];
    }

    private sealed record ChunkMetadata(
        string DocId,
        string SourceFile,
        string SourcePath,
        string SourceType,
        int ChunkIndex,
        string Text,
        string Sha256,
        string IndexedUtc);

    #region Native C ABI Delegates

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr EpzeroLastErrorDelegate();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr EpzeroVersionDelegate();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void EpzeroStringFreeDelegate(IntPtr s);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr EpzeroStoreOpenDelegate(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string dir,
        uint dim,
        int metric,
        nuint maxElements,
        uint m,
        uint efConstruction,
        int syncMode,
        int enableText);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int EpzeroStoreUpsertDelegate(
        IntPtr store,
        ulong label,
        [In] float[] vector,
        uint dim,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? textUtf8,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? metadataJsonUtf8);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int EpzeroStoreRemoveDelegate(
        IntPtr store,
        ulong label);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int EpzeroStoreSearchDenseDelegate(
        IntPtr store,
        [In] float[] query,
        uint dim,
        nuint k,
        uint ef,
        [Out] ulong[] outLabels,
        [Out] float[] outScores,
        out nuint outCount);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int EpzeroStoreSearchHybridDelegate(
        IntPtr store,
        [In] float[]? query,
        uint dim,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? queryTextUtf8,
        nuint k,
        uint ef,
        double vecWeight,
        double textWeight,
        double rrfK,
        [Out] ulong[] outLabels,
        [Out] float[] outScores,
        out nuint outCount);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int EpzeroStoreGetVectorDelegate(
        IntPtr store,
        ulong label,
        [Out] float[] outVector,
        uint dim);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr EpzeroStoreGetMetadataJsonDelegate(
        IntPtr store,
        ulong label);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int EpzeroStoreLiveLabelsDelegate(
        IntPtr store,
        [Out] ulong[]? outLabels,
        nuint capacity,
        out nuint outCount);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate nuint EpzeroStoreCountDelegate(
        IntPtr store);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int EpzeroStoreFlushDelegate(
        IntPtr store);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int EpzeroStoreCompactDelegate(
        IntPtr store);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr EpzeroStoreHealthJsonDelegate(
        IntPtr store);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void EpzeroStoreCloseDelegate(
        IntPtr store);

    #endregion

    private sealed class NativeEpzeroApi
    {
        private static readonly ConcurrentDictionary<string, NativeEpzeroApi> LoadedCache =
            new(StringComparer.OrdinalIgnoreCase);

        public IntPtr LibraryHandle { get; }
        public string LibrarySource { get; }
        public EpzeroLastErrorDelegate LastError { get; }
        public EpzeroVersionDelegate Version { get; }
        public EpzeroStringFreeDelegate StringFree { get; }
        public EpzeroStoreOpenDelegate StoreOpen { get; }
        public EpzeroStoreUpsertDelegate StoreUpsert { get; }
        public EpzeroStoreRemoveDelegate StoreRemove { get; }
        public EpzeroStoreSearchDenseDelegate StoreSearchDense { get; }
        public EpzeroStoreSearchHybridDelegate StoreSearchHybrid { get; }
        public EpzeroStoreGetVectorDelegate StoreGetVector { get; }
        public EpzeroStoreGetMetadataJsonDelegate StoreGetMetadataJson { get; }
        public EpzeroStoreLiveLabelsDelegate StoreLiveLabels { get; }
        public EpzeroStoreCountDelegate StoreCount { get; }
        public EpzeroStoreFlushDelegate StoreFlush { get; }
        public EpzeroStoreCompactDelegate StoreCompact { get; }
        public EpzeroStoreHealthJsonDelegate StoreHealthJson { get; }
        public EpzeroStoreCloseDelegate StoreClose { get; }

        private NativeEpzeroApi(
            IntPtr libraryHandle,
            string librarySource,
            EpzeroLastErrorDelegate lastError,
            EpzeroVersionDelegate version,
            EpzeroStringFreeDelegate stringFree,
            EpzeroStoreOpenDelegate storeOpen,
            EpzeroStoreUpsertDelegate storeUpsert,
            EpzeroStoreRemoveDelegate storeRemove,
            EpzeroStoreSearchDenseDelegate storeSearchDense,
            EpzeroStoreSearchHybridDelegate storeSearchHybrid,
            EpzeroStoreGetVectorDelegate storeGetVector,
            EpzeroStoreGetMetadataJsonDelegate storeGetMetadataJson,
            EpzeroStoreLiveLabelsDelegate storeLiveLabels,
            EpzeroStoreCountDelegate storeCount,
            EpzeroStoreFlushDelegate storeFlush,
            EpzeroStoreCompactDelegate storeCompact,
            EpzeroStoreHealthJsonDelegate storeHealthJson,
            EpzeroStoreCloseDelegate storeClose)
        {
            LibraryHandle = libraryHandle;
            LibrarySource = librarySource;
            LastError = lastError;
            Version = version;
            StringFree = stringFree;
            StoreOpen = storeOpen;
            StoreUpsert = storeUpsert;
            StoreRemove = storeRemove;
            StoreSearchDense = storeSearchDense;
            StoreSearchHybrid = storeSearchHybrid;
            StoreGetVector = storeGetVector;
            StoreGetMetadataJson = storeGetMetadataJson;
            StoreLiveLabels = storeLiveLabels;
            StoreCount = storeCount;
            StoreFlush = storeFlush;
            StoreCompact = storeCompact;
            StoreHealthJson = storeHealthJson;
            StoreClose = storeClose;
        }

        public static bool TryLoad(string? explicitDllPath, out NativeEpzeroApi? api, out string? error)
        {
            api = null;
            error = null;

            if (!string.IsNullOrWhiteSpace(explicitDllPath))
            {
                string full = Path.GetFullPath(explicitDllPath);
                if (!File.Exists(full))
                {
                    error = $"epzero_c.dll not found at '{full}'.";
                    return false;
                }
                return TryLoadFromPath(full, out api, out error);
            }

            string? envPath = Environment.GetEnvironmentVariable("KAIRO_EPZERO_DLL");
            if (!string.IsNullOrWhiteSpace(envPath))
            {
                string fullEnv = Path.GetFullPath(envPath.Trim());
                if (File.Exists(fullEnv) && TryLoadFromPath(fullEnv, out api, out error))
                    return true;
                error ??= $"KAIRO_EPZERO_DLL='{fullEnv}' could not be loaded.";
                return false;
            }

            string baseDirDll = Path.Combine(AppContext.BaseDirectory, "epzero_c.dll");
            if (File.Exists(baseDirDll) && TryLoadFromPath(Path.GetFullPath(baseDirDll), out api, out error))
                return true;

            const string defaultKey = "epzero_c";
            if (LoadedCache.TryGetValue(defaultKey, out var cachedDefault))
            {
                api = cachedDefault;
                return true;
            }

            if (NativeLibrary.TryLoad(defaultKey, typeof(NativeEpzeroVectorStore).Assembly, null, out IntPtr defaultHandle))
            {
                if (TryBindExports(defaultHandle, defaultKey, out api, out error))
                {
                    LoadedCache.TryAdd(defaultKey, api!);
                    return true;
                }
                NativeLibrary.Free(defaultHandle);
                return false;
            }

            error = "epzero_c.dll not found (checked KAIRO_EPZERO_DLL, AppContext.BaseDirectory, and system library search path).";
            return false;
        }

        private static bool TryLoadFromPath(string fullPath, out NativeEpzeroApi? api, out string? error)
        {
            error = null;
            if (LoadedCache.TryGetValue(fullPath, out var cached))
            {
                api = cached;
                return true;
            }

            if (!NativeLibrary.TryLoad(fullPath, out IntPtr handle))
            {
                api = null;
                error = $"NativeLibrary.TryLoad failed for '{fullPath}'.";
                return false;
            }

            if (!TryBindExports(handle, fullPath, out api, out error))
            {
                NativeLibrary.Free(handle);
                return false;
            }

            LoadedCache.TryAdd(fullPath, api!);
            return true;
        }

        private static bool TryBindExports(IntPtr handle, string source, out NativeEpzeroApi? api, out string? error)
        {
            api = null;
            error = null;

            if (!TryGet<EpzeroLastErrorDelegate>(handle, "epzero_last_error", out var lastError, out error) ||
                !TryGet<EpzeroVersionDelegate>(handle, "epzero_version", out var version, out error) ||
                !TryGet<EpzeroStringFreeDelegate>(handle, "epzero_string_free", out var stringFree, out error) ||
                !TryGet<EpzeroStoreOpenDelegate>(handle, "epzero_store_open", out var storeOpen, out error) ||
                !TryGet<EpzeroStoreUpsertDelegate>(handle, "epzero_store_upsert", out var storeUpsert, out error) ||
                !TryGet<EpzeroStoreRemoveDelegate>(handle, "epzero_store_remove", out var storeRemove, out error) ||
                !TryGet<EpzeroStoreSearchDenseDelegate>(handle, "epzero_store_search_dense", out var storeSearchDense, out error) ||
                !TryGet<EpzeroStoreSearchHybridDelegate>(handle, "epzero_store_search_hybrid", out var storeSearchHybrid, out error) ||
                !TryGet<EpzeroStoreGetVectorDelegate>(handle, "epzero_store_get_vector", out var storeGetVector, out error) ||
                !TryGet<EpzeroStoreGetMetadataJsonDelegate>(handle, "epzero_store_get_metadata_json", out var storeGetMetadataJson, out error) ||
                !TryGet<EpzeroStoreLiveLabelsDelegate>(handle, "epzero_store_live_labels", out var storeLiveLabels, out error) ||
                !TryGet<EpzeroStoreCountDelegate>(handle, "epzero_store_count", out var storeCount, out error) ||
                !TryGet<EpzeroStoreFlushDelegate>(handle, "epzero_store_flush", out var storeFlush, out error) ||
                !TryGet<EpzeroStoreCompactDelegate>(handle, "epzero_store_compact", out var storeCompact, out error) ||
                !TryGet<EpzeroStoreHealthJsonDelegate>(handle, "epzero_store_health_json", out var storeHealthJson, out error) ||
                !TryGet<EpzeroStoreCloseDelegate>(handle, "epzero_store_close", out var storeClose, out error))
            {
                return false;
            }

            api = new NativeEpzeroApi(
                handle,
                source,
                lastError!,
                version!,
                stringFree!,
                storeOpen!,
                storeUpsert!,
                storeRemove!,
                storeSearchDense!,
                storeSearchHybrid!,
                storeGetVector!,
                storeGetMetadataJson!,
                storeLiveLabels!,
                storeCount!,
                storeFlush!,
                storeCompact!,
                storeHealthJson!,
                storeClose!);
            return true;
        }

        private static bool TryGet<T>(IntPtr handle, string exportName, out T? del, out string? error) where T : Delegate
        {
            if (!NativeLibrary.TryGetExport(handle, exportName, out IntPtr addr) || addr == IntPtr.Zero)
            {
                del = null;
                error = $"Missing required export '{exportName}' in epzero_c.dll.";
                return false;
            }
            del = Marshal.GetDelegateForFunctionPointer<T>(addr);
            error = null;
            return true;
        }

        public string GetLastErrorMessage()
        {
            IntPtr ptr = LastError();
            return ptr == IntPtr.Zero ? "" : Marshal.PtrToStringUTF8(ptr) ?? "";
        }

        public string GetVersionString()
        {
            IntPtr ptr = Version();
            return ptr == IntPtr.Zero ? "unknown" : Marshal.PtrToStringUTF8(ptr) ?? "unknown";
        }
    }

    private sealed class EpzeroStoreSafeHandle : SafeHandle
    {
        private readonly EpzeroStoreCloseDelegate _close;

        public EpzeroStoreSafeHandle(IntPtr existingHandle, EpzeroStoreCloseDelegate close)
            : base(IntPtr.Zero, ownsHandle: true)
        {
            _close = close;
            SetHandle(existingHandle);
        }

        public override bool IsInvalid => handle == IntPtr.Zero;

        protected override bool ReleaseHandle()
        {
            _close(handle);
            return true;
        }
    }

    private readonly string _storeDir;
    private readonly int _dim;
    private readonly object _lock = new();
    private readonly Dictionary<string, SourceRecord> _sources = new(StringComparer.OrdinalIgnoreCase);

    private NativeEpzeroApi? _api;
    private EpzeroStoreSafeHandle? _handle;
    private bool _available;
    private bool _disposed;
    private string _version = "unknown";

    /// <summary>True when <c>epzero_c.dll</c> loaded cleanly and the durable native store is open.</summary>
    public bool IsAvailable
    {
        get { lock (_lock) return _available && !_disposed && _handle is { IsInvalid: false, IsClosed: false }; }
    }

    /// <summary>Why the native store could not initialize, or <c>null</c> when active.</summary>
    public string? StartError { get; private set; }

    /// <summary>Resolved path or library name used to load <c>epzero_c.dll</c>.</summary>
    public string? LoadedLibraryPath { get; private set; }

    public string Version => _version;

    public string BackendName => IsAvailable
        ? "Epzero Native C++20 (epzero_c.dll)"
        : "Epzero Native (Unavailable)";

    public bool IsEpzeroActive => IsAvailable;

    public int ChunkCount
    {
        get
        {
            lock (_lock)
            {
                if (!IsAvailableUnsafe()) return 0;
                return checked((int)_api!.StoreCount(_handle!.DangerousGetHandle()));
            }
        }
    }

    public NativeEpzeroVectorStore(string storeDir, int dim = 384, string? dllPath = null)
    {
        _storeDir = Path.GetFullPath(storeDir);
        _dim = dim;

        if (dim <= 0)
        {
            StartError = "dim must be greater than 0.";
            return;
        }

        if (!NativeEpzeroApi.TryLoad(dllPath, out var api, out var loadErr) || api == null)
        {
            StartError = loadErr ?? "Could not load epzero_c.dll.";
            return;
        }

        try
        {
            Directory.CreateDirectory(_storeDir);
            IntPtr raw = api.StoreOpen(
                _storeDir,
                (uint)_dim,
                EpzeroMetricCosine,
                DefaultMaxElements,
                DefaultM,
                DefaultEfConstruction,
                EpzeroSyncAlways,
                enableText: 1);

            if (raw == IntPtr.Zero)
            {
                string nativeErr = api.GetLastErrorMessage();
                StartError = string.IsNullOrWhiteSpace(nativeErr)
                    ? $"epzero_store_open failed for '{_storeDir}'."
                    : nativeErr;
                return;
            }

            _api = api;
            _handle = new EpzeroStoreSafeHandle(raw, api.StoreClose);
            LoadedLibraryPath = api.LibrarySource;
            _version = api.GetVersionString();
            _available = true;
            StartError = null;

            RebuildSourceIndexLocked();
        }
        catch (Exception ex)
        {
            _handle?.Dispose();
            _handle = null;
            _api = null;
            _available = false;
            StartError = ex.Message;
        }
    }

    public VectorStoreHealth GetHealth()
    {
        lock (_lock)
        {
            if (!IsAvailableUnsafe())
            {
                return new VectorStoreHealth(
                    BackendName, false, _version, "unavailable", Environment.MachineName, false, 0, 0,
                    StartError ?? "Native Epzero store is not open.");
            }

            IntPtr ptr = _handle!.DangerousGetHandle();
            int liveCount = checked((int)_api!.StoreCount(ptr));
            string advice = liveCount < 32
                ? $"Exact-grade HNSW active ({liveCount} chunks; auto-calibrates at >=32 chunks)"
                : "Healthy";

            IntPtr jsonPtr = _api.StoreHealthJson(ptr);
            if (jsonPtr != IntPtr.Zero)
            {
                try
                {
                    string json = Marshal.PtrToStringUTF8(jsonPtr) ?? "{}";
                    using var doc = JsonDocument.Parse(json);
                    var root = doc.RootElement;
                    if (root.TryGetProperty("live", out var liveEl) && liveEl.TryGetInt32(out int parsedLive))
                        liveCount = parsedLive;
                    if (liveCount >= 32 &&
                        root.TryGetProperty("advice", out var advEl) &&
                        advEl.ValueKind == JsonValueKind.Array &&
                        advEl.GetArrayLength() > 0)
                    {
                        advice = advEl[0].GetString() ?? advice;
                    }
                }
                catch (JsonException) { }
                finally
                {
                    _api.StringFree(jsonPtr);
                }
            }

            return new VectorStoreHealth(
                BackendName,
                true,
                _version,
                "native-simd",
                Environment.MachineName,
                IsDurable: true,
                liveCount,
                _sources.Count,
                advice);
        }
    }

    public IReadOnlyList<RagSourceInfo> ListSources()
    {
        lock (_lock)
        {
            EnsureAvailableLocked();
            return _sources.Values
                .Select(s => new RagSourceInfo(s.SourceFile, s.SourcePath, s.SourceType, s.Sha256, s.Labels.Count, s.IndexedUtc))
                .OrderBy(s => s.SourceFile, StringComparer.OrdinalIgnoreCase)
                .ToList();
        }
    }

    public (int Added, double ElapsedMs) UpsertSource(
        string sourceFile,
        string sourcePath,
        string sourceType,
        string sha256,
        IReadOnlyList<RagChunkPayload> chunks)
    {
        ArgumentNullException.ThrowIfNull(sourceFile);
        ArgumentNullException.ThrowIfNull(chunks);

        lock (_lock)
        {
            EnsureAvailableLocked();
            var sw = Stopwatch.StartNew();

            if (chunks.Count == 0)
            {
                RemoveSourceLocked(sourceFile);
                sw.Stop();
                return (0, Math.Round(sw.Elapsed.TotalMilliseconds, 2));
            }

            // Validate all chunk vectors up front so invalid payloads fail atomically before any write.
            for (int i = 0; i < chunks.Count; i++)
            {
                float[] emb = chunks[i].Embedding;
                if (emb == null || emb.Length != _dim)
                    throw new VectorStoreException($"Chunk {chunks[i].ChunkIndex} embedding length {emb?.Length ?? 0} does not match store dim {_dim}.");
                for (int d = 0; d < emb.Length; d++)
                {
                    if (!float.IsFinite(emb[d]))
                        throw new VectorStoreException($"Chunk {chunks[i].ChunkIndex} embedding contains non-finite value at index {d}.");
                }
            }

            IntPtr ptr = _handle!.DangerousGetHandle();
            string indexedUtc = DateTimeOffset.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ");

            HashSet<ulong> oldLabels = _sources.TryGetValue(sourceFile, out var existing)
                ? [.. existing.Labels]
                : [];

            var newRecord = new SourceRecord
            {
                SourceFile = sourceFile,
                SourcePath = string.IsNullOrEmpty(sourcePath) ? sourceFile : sourcePath,
                SourceType = string.IsNullOrEmpty(sourceType) ? "doc" : sourceType,
                Sha256 = sha256 ?? "",
                IndexedUtc = indexedUtc
            };

            foreach (var chunk in chunks)
            {
                string docId = $"{sourceFile}#{chunk.ChunkIndex}";
                ulong label = ComputeLabel(sourceFile, chunk.ChunkIndex);
                string metaJson = JsonSerializer.Serialize(new
                {
                    doc_id = docId,
                    source_file = sourceFile,
                    source_path = newRecord.SourcePath,
                    source_type = newRecord.SourceType,
                    chunk_index = chunk.ChunkIndex,
                    text = chunk.Text,
                    sha256 = newRecord.Sha256,
                    indexed_utc = indexedUtc
                });

                int rc = _api!.StoreUpsert(ptr, label, chunk.Embedding, (uint)_dim, chunk.Text, metaJson);
                ThrowIfNativeError(rc, "epzero_store_upsert");
                newRecord.Labels.Add(label);
            }

            foreach (ulong stale in oldLabels)
            {
                if (!newRecord.Labels.Contains(stale))
                {
                    int rc = _api!.StoreRemove(ptr, stale);
                    ThrowIfNativeError(rc, "epzero_store_remove");
                }
            }

            ThrowIfNativeError(_api!.StoreFlush(ptr), "epzero_store_flush");

            // Replace case-insensitively while preserving the newly supplied casing for SourceFile.
            _sources.Remove(sourceFile);
            _sources[sourceFile] = newRecord;

            sw.Stop();
            return (chunks.Count, Math.Round(sw.Elapsed.TotalMilliseconds, 2));
        }
    }

    public (IReadOnlyList<RagSearchHit> Hits, double ElapsedMs, string EffectiveMode) Search(
        float[]? queryEmbedding,
        string queryText,
        int topK = 4,
        string mode = "hybrid",
        string? sourceTypeFilter = null)
    {
        lock (_lock)
        {
            EnsureAvailableLocked();
            var sw = Stopwatch.StartNew();

            IntPtr ptr = _handle!.DangerousGetHandle();
            int live = checked((int)_api!.StoreCount(ptr));
            if (live == 0 || topK <= 0)
                return ([], 0, mode);

            bool hasVec = queryEmbedding is { Length: > 0 };
            if (hasVec)
            {
                if (queryEmbedding!.Length != _dim)
                    throw new VectorStoreException($"Expected a query vector with {_dim} finite values, got {queryEmbedding.Length}.");
                for (int i = 0; i < queryEmbedding.Length; i++)
                {
                    if (!float.IsFinite(queryEmbedding[i]))
                        throw new VectorStoreException($"Query vector contains a non-finite value at index {i}.");
                }
            }

            bool hasText = !string.IsNullOrWhiteSpace(queryText);
            string effectiveMode = mode;
            if (mode == "hybrid" && (!hasVec || !hasText))
                effectiveMode = hasVec ? "dense" : "keyword";

            if ((effectiveMode == "dense" && !hasVec) ||
                (effectiveMode == "keyword" && !hasText) ||
                (!hasVec && !hasText))
            {
                return ([], 0, effectiveMode);
            }

            int fetchK = string.IsNullOrWhiteSpace(sourceTypeFilter)
                ? Math.Min(topK, live)
                : Math.Min(live, Math.Max(topK * 16, 128));

            var outLabels = new ulong[fetchK];
            var outScores = new float[fetchK];
            nuint outCount;

            if (effectiveMode == "dense")
            {
                int rc = _api.StoreSearchDense(
                    ptr,
                    queryEmbedding!,
                    (uint)_dim,
                    (nuint)fetchK,
                    SearchEf,
                    outLabels,
                    outScores,
                    out outCount);
                ThrowIfNativeError(rc, "epzero_store_search_dense");
            }
            else if (effectiveMode == "keyword")
            {
                int rc = _api.StoreSearchHybrid(
                    ptr,
                    query: null,
                    dim: 0,
                    queryTextUtf8: queryText,
                    k: (nuint)fetchK,
                    ef: SearchEf,
                    vecWeight: 0.0,
                    textWeight: 1.0,
                    rrfK: 60.0,
                    outLabels: outLabels,
                    outScores: outScores,
                    outCount: out outCount);
                ThrowIfNativeError(rc, "epzero_store_search_hybrid");
            }
            else
            {
                int rc = _api.StoreSearchHybrid(
                    ptr,
                    query: queryEmbedding,
                    dim: (uint)_dim,
                    queryTextUtf8: queryText,
                    k: (nuint)fetchK,
                    ef: SearchEf,
                    vecWeight: 1.0,
                    textWeight: 1.0,
                    rrfK: 60.0,
                    outLabels: outLabels,
                    outScores: outScores,
                    outCount: out outCount);
                ThrowIfNativeError(rc, "epzero_store_search_hybrid");
            }

            double[]? normalizedQuery = hasVec ? NormalizeToFloat64(queryEmbedding!) : null;
            float[]? vecScratch = normalizedQuery != null ? new float[_dim] : null;
            var hits = new List<RagSearchHit>(Math.Min(topK, (int)outCount));

            for (int i = 0; i < (int)outCount && hits.Count < topK; i++)
            {
                ulong label = outLabels[i];
                var meta = ReadMetadataLocked(ptr, label);
                if (meta == null) continue;

                if (!string.IsNullOrWhiteSpace(sourceTypeFilter) &&
                    !meta.SourceType.Equals(sourceTypeFilter, StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                double denseSim = outScores[i];
                if (normalizedQuery != null && vecScratch != null)
                {
                    denseSim = 0.0;
                    int vrc = _api.StoreGetVector(ptr, label, vecScratch, (uint)_dim);
                    if (vrc == EpzeroOk)
                        denseSim = CosineAgainstUnitFloat64(normalizedQuery, vecScratch);
                }

                double rrfScore = effectiveMode == "dense" ? denseSim : outScores[i];
                hits.Add(new RagSearchHit(
                    meta.SourceFile,
                    meta.ChunkIndex,
                    meta.Text,
                    Math.Round(denseSim, 4),
                    Math.Round(rrfScore, 5),
                    meta.SourceType));
            }

            sw.Stop();
            return (hits, Math.Round(sw.Elapsed.TotalMilliseconds, 2), effectiveMode);
        }
    }

    public int RemoveSource(string sourceFile)
    {
        lock (_lock)
        {
            EnsureAvailableLocked();
            return RemoveSourceLocked(sourceFile);
        }
    }

    /// <summary>Compacts tombstones, writes fresh snapshots, and truncates WALs.</summary>
    public double Compact()
    {
        lock (_lock)
        {
            EnsureAvailableLocked();
            var sw = Stopwatch.StartNew();
            ThrowIfNativeError(_api!.StoreCompact(_handle!.DangerousGetHandle()), "epzero_store_compact");
            sw.Stop();
            return Math.Round(sw.Elapsed.TotalMilliseconds, 2);
        }
    }

    public double MaintainAndCheckpoint() => Compact();

    public void Clear()
    {
        lock (_lock)
        {
            EnsureAvailableLocked();
            IntPtr ptr = _handle!.DangerousGetHandle();
            ulong[] labels = GetLiveLabelsLocked(ptr);
            foreach (ulong label in labels)
            {
                int rc = _api!.StoreRemove(ptr, label);
                ThrowIfNativeError(rc, "epzero_store_remove");
            }
            _sources.Clear();
            ThrowIfNativeError(_api!.StoreCompact(ptr), "epzero_store_compact");
        }
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
            _available = false;
            _sources.Clear();
            _handle?.Dispose();
            _handle = null;
        }
    }

    private int RemoveSourceLocked(string sourceFile)
    {
        if (!_sources.TryGetValue(sourceFile, out var entry))
            return 0;

        IntPtr ptr = _handle!.DangerousGetHandle();
        int removed = 0;
        foreach (ulong label in entry.Labels)
        {
            int rc = _api!.StoreRemove(ptr, label);
            ThrowIfNativeError(rc, "epzero_store_remove");
            removed++;
        }
        ThrowIfNativeError(_api!.StoreFlush(ptr), "epzero_store_flush");
        _sources.Remove(sourceFile);
        return removed;
    }

    private void RebuildSourceIndexLocked()
    {
        _sources.Clear();
        IntPtr ptr = _handle!.DangerousGetHandle();
        ulong[] labels = GetLiveLabelsLocked(ptr);
        foreach (ulong label in labels)
        {
            var meta = ReadMetadataLocked(ptr, label);
            if (meta == null) continue;

            if (!_sources.TryGetValue(meta.SourceFile, out var record))
            {
                record = new SourceRecord
                {
                    SourceFile = meta.SourceFile,
                    SourcePath = meta.SourcePath,
                    SourceType = meta.SourceType,
                    Sha256 = meta.Sha256,
                    IndexedUtc = meta.IndexedUtc
                };
                _sources[meta.SourceFile] = record;
            }
            record.Labels.Add(label);
        }
    }

    private ulong[] GetLiveLabelsLocked(IntPtr ptr)
    {
        ThrowIfNativeError(_api!.StoreLiveLabels(ptr, null, 0, out nuint total), "epzero_store_live_labels");
        if (total == 0) return [];
        var labels = new ulong[(int)total];
        ThrowIfNativeError(_api.StoreLiveLabels(ptr, labels, total, out nuint actual), "epzero_store_live_labels");
        if ((int)actual < labels.Length)
            Array.Resize(ref labels, (int)actual);
        return labels;
    }

    private ChunkMetadata? ReadMetadataLocked(IntPtr ptr, ulong label)
    {
        IntPtr jsonPtr = _api!.StoreGetMetadataJson(ptr, label);
        if (jsonPtr == IntPtr.Zero) return null;

        try
        {
            string json = Marshal.PtrToStringUTF8(jsonPtr) ?? "";
            if (string.IsNullOrWhiteSpace(json)) return null;

            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            string docId = root.TryGetProperty("doc_id", out var d) ? d.GetString() ?? label.ToString() : label.ToString();
            string sourceFile = root.TryGetProperty("source_file", out var sf) ? sf.GetString() ?? docId : docId;
            string sourcePath = root.TryGetProperty("source_path", out var sp) ? sp.GetString() ?? sourceFile : sourceFile;
            string sourceType = root.TryGetProperty("source_type", out var st) ? st.GetString() ?? "doc" : "doc";
            int chunkIndex = root.TryGetProperty("chunk_index", out var ci) && ci.TryGetInt32(out int idx) ? idx : 0;
            string text = root.TryGetProperty("text", out var tx) ? tx.GetString() ?? "" : "";
            string sha256 = root.TryGetProperty("sha256", out var sh) ? sh.GetString() ?? "" : "";
            string indexedUtc = root.TryGetProperty("indexed_utc", out var iu) ? iu.GetString() ?? "" : "";

            return new ChunkMetadata(docId, sourceFile, sourcePath, sourceType, chunkIndex, text, sha256, indexedUtc);
        }
        catch (JsonException)
        {
            return null;
        }
        finally
        {
            _api.StringFree(jsonPtr);
        }
    }

    private bool IsAvailableUnsafe() =>
        _available && !_disposed && _api != null && _handle is { IsInvalid: false, IsClosed: false };

    private void EnsureAvailableLocked()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!IsAvailableUnsafe())
            throw new VectorStoreException($"Native Epzero store is not available ({StartError ?? "not initialized"}).");
    }

    private void ThrowIfNativeError(int rc, string operation)
    {
        if (rc == EpzeroOk) return;
        string detail = _api?.GetLastErrorMessage() ?? "";
        string suffix = string.IsNullOrWhiteSpace(detail) ? $"code {rc}" : $"{detail} (code {rc})";
        throw new VectorStoreException($"Native Epzero {operation} failed: {suffix}");
    }

    /// <summary>
    /// Deterministic 64-bit label derived from case-insensitive <c>source_file</c> and chunk index.
    /// </summary>
    internal static ulong ComputeLabel(string sourceFile, int chunkIndex)
    {
        string normalizedDocId = $"{sourceFile.ToLowerInvariant()}#{chunkIndex}";
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(normalizedDocId));
        return BinaryPrimitives.ReadUInt64LittleEndian(hash);
    }

    private static double[]? NormalizeToFloat64(float[] vector)
    {
        var result = new double[vector.Length];
        double normSq = 0.0;
        for (int i = 0; i < vector.Length; i++)
        {
            double v = vector[i];
            result[i] = v;
            normSq += v * v;
        }
        double norm = Math.Sqrt(normSq);
        if (norm <= 0.0) return null;
        for (int i = 0; i < result.Length; i++)
            result[i] /= norm;
        return result;
    }

    private static double CosineAgainstUnitFloat64(double[] unitQuery, float[] storedVector)
    {
        int n = Math.Min(unitQuery.Length, storedVector.Length);
        double dot = 0.0;
        double vecNormSq = 0.0;
        for (int i = 0; i < n; i++)
        {
            double v = storedVector[i];
            dot += unitQuery[i] * v;
            vecNormSq += v * v;
        }
        double vecNorm = Math.Sqrt(vecNormSq);
        if (vecNorm <= 0.0) return 0.0;
        return Math.Clamp(dot / vecNorm, -1.0, 1.0);
    }
}
