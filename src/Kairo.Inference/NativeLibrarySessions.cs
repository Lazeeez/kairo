using Kairo.Core;
using System.Diagnostics;

namespace Kairo.Inference;

// Never leave independent writable WAL handles open in the app, daemon and CLI.
// A new native session sees the previous writer's complete, recovered state.
internal sealed class NativeLibrarySessions(string directory, int dim = 384) : IVectorStore
{
    private bool _disposed;
    public string BackendName => "Epzero Native C++20 (epzero_c.dll)";
    public bool IsEpzeroActive => !_disposed;
    internal static NativeEpzeroVectorStore Open(string path, int dimension = 384)
    {
        var elapsed = Stopwatch.StartNew();
        while (true)
        {
            var store = new NativeEpzeroVectorStore(path, dimension);
            if (!store.IsBusy || elapsed.ElapsedMilliseconds >= 3000) return store;
            store.Dispose();
            Thread.Sleep(25);
        }
    }

    private T Run<T>(Func<NativeEpzeroVectorStore, T> action)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var store = Open(directory, dim);
        if (!store.IsAvailable) throw new VectorStoreException(store.StartError ?? "Cannot open native library.");
        return action(store);
    }

    public int ChunkCount => Run(s => s.ChunkCount);
    public VectorStoreHealth GetHealth() => Run(s => s.GetHealth());
    public IReadOnlyList<RagSourceInfo> ListSources() => Run(s => s.ListSources());
    public (int Added, double ElapsedMs) UpsertSource(string sourceFile, string sourcePath, string sourceType,
        string sha256, IReadOnlyList<RagChunkPayload> chunks) =>
        Run(s => s.UpsertSource(sourceFile, sourcePath, sourceType, sha256, chunks));
    public (IReadOnlyList<RagSearchHit> Hits, double ElapsedMs, string EffectiveMode) Search(
        float[]? queryEmbedding, string queryText, int topK = 4, string mode = "hybrid", string? sourceTypeFilter = null) =>
        Run(s => s.Search(queryEmbedding, queryText, topK, mode, sourceTypeFilter));
    public int RemoveSource(string sourceFile) => Run(s => s.RemoveSource(sourceFile));
    public double MaintainAndCheckpoint() => Run(s => s.MaintainAndCheckpoint());
    public void Clear() => Run(s => { s.Clear(); return 0; });
    public void Dispose() => _disposed = true;
}
