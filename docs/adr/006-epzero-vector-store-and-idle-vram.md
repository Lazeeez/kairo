# ADR-006: Epzero C++20 Hybrid Vector Store & Game-Aware Idle VRAM Reclamation

- **Status:** Accepted (v4.0)
- **Context:**
  1. In Kairo v3.0, local RAG stored 384-dim `multilingual-e5-small` vectors in a flat JSON file (`rag_index.json`) scanned linearly ($O(N)$ scalar cosine loop). While sub-millisecond for 50 chunks, flat JSON bloats disk size (~4×), lacks ACID crash safety, offers no BM25 lexical matching for exact error codes/IDs/Japanese part numbers, and scales poorly beyond a few thousand chunks.
  2. In Kairo v3.0, once `Phi-4-mini` (3.41 GB) or `Qwen2.5-1.5B` (1.34 GB) loaded onto the RTX 4050 GPU via DirectML, it remained resident in VRAM indefinitely—even if the user stopped using Kairo and launched a fullscreen Direct3D game, Blender, or another GPU workload.

## Decisions

### 1. Embedded Hybrid Vector Database via Epzero C++20 (`IVectorStore`)
- Introduced `IVectorStore` in `Kairo.Inference` with **`EpzeroVectorStore`** as the primary backend and **`InMemorySimdVectorStore`** (`System.Numerics.Vector<float>` hardware SIMD + BM25 RRF) as a zero-dependency fallback.
- `EpzeroVectorStore` wraps **`epzero 1.4.0`** (built from scratch in C++20 with AVX2/NEON SIMD HNSW, native BM25 full-text search, Reciprocal Rank Fusion `mode="hybrid"`, structured metadata filtering `where`, facets, and crash-safe **CRC32C Write-Ahead Log** persistence) over a **zero-port persistent stdio JSON-RPC bridge** (`python/epzero_worker.py`).
- **Why stdio instead of a TCP HTTP server?** Zero port collisions, zero Windows Firewall prompts, zero loopback network exposure (preserving strict local-only privacy), while keeping the C++20 HNSW graph warm in RAM across queries.
- Added **SHA-256 content-hash incremental indexing** (skips unchanged files on re-ingest), live **`FileSystemWatcher`** auto-reindexing for watched folders, and multi-source metadata tagging (`source_type="doc" | "meeting" | "snip"`) so Meeting Copilot transcripts are searchable alongside PDFs and code.

### 2. Game- & App-Aware Idle VRAM Reclamation (`Kairo.Daemon`)
- Extended `HardwareProbeService` with Win32 `SHQueryUserNotificationState` (`shell32.dll`) to detect fullscreen Direct3D games (`QUNS_RUNNING_D3D_FULL_SCREEN`), presentation mode, and fullscreen busy apps.
- Extended `LocalSlmEngine` with `TryReclaimVramIfIdleOrContended`, invoked every 20 seconds by `Kairo.Daemon`'s watchdog:
  - Releases DirectML GPU SLM VRAM immediately if a fullscreen Direct3D app/game is detected while Kairo has been idle ≥ 10 s;
  - Releases GPU VRAM if external DXGI VRAM demand pushes free VRAM `< 900 MB` while idle ≥ 15 s;
  - Releases GPU VRAM after 5 minutes of inactivity.
- Emits native Windows ETW Event ID 9 (`VramReclaimed`) captured by `packaging/Kairo.wprp` for correlation in **Windows Performance Analyzer (WPA)**.

## Consequences
- **Positive:** Crash-safe durable WAL storage, native AVX2 HNSW + BM25 hybrid retrieval, instant exact-identifier + multilingual EN/JA recall, unified searchable memory across Docs & Meetings, and respectful GPU VRAM coexistence with games/creative apps on 6 GB laptops.
- **Trade-off:** First prompt after an idle VRAM reclaim incurs a one-time DirectML model reload (~1.5–3.2 s depending on tier), which is far better than silently starving a foreground game or creative app of 3.4 GB of VRAM.
- **Amendment (December 2026):** The first version reopened the store *without* its lock whenever another Kairo process held it. Two writers then overwrote each other's log and lost documents. Workers now hand the store over to each other and never open it unlocked (see [ARCHITECTURE.md](../ARCHITECTURE.md), section 5). Files with the same name in different folders are also kept apart now. Before, the last one indexed replaced the others.
