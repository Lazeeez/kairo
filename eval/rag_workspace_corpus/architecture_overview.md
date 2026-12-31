# Kairo v4.2 System Architecture Overview

Kairo separates its lightweight WPF command bar (`Kairo.App`, ~75 MB RAM) from the stateful inference host (`Kairo.Daemon`) over a local Windows Named Pipe (`\\.\pipe\Kairo.AI.v1`).

## Three-Tier Local Vector Store

1. **Tier 1 — Native In-Process C++20 (`epzero_c.dll`)**:
   Loaded via `NativeLibrary.TryLoad` from `KAIRO_EPZERO_DLL`, `AppContext.BaseDirectory\epzero_c.dll`, or system library paths. Executes AVX2/NEON HNSW dense search and Okapi BM25 hybrid Reciprocal Rank Fusion (RRF) directly inside the daemon process with zero Python subprocess overhead and CRC32C WAL durability (`epzero_native_store`).
2. **Tier 2 — Python Stdio JSON-RPC Worker (`epzero_worker.py`)**:
   Automatic fallback when `epzero_c.dll` is absent. Coordinates multi-process access via cooperative handoff lock files (`_kairo_want.*`) and manifest verification (`_kairo_sources.json`).
3. **Tier 3 — Built-in SIMD Fallback (`InMemorySimdVectorStore`)**:
   Uses hardware `Vector<float>` dot product plus keyword RRF, persisting chunks to Windows DPAPI-encrypted `rag_index_fallback.dat` under a cross-process `Mutex`.

## Memory Pressure Watchdog

When free system RAM drops below 1.8 GB, the daemon's LRU session watchdog evicts idle ONNX helper sessions (`ResNet-18`, `CLIP`, `mBERT NER`) while active leases (`SessionLease`) remain safely pinned until inference completes.
