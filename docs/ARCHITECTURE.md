# Kairo System Architecture

Kairo is a local-first multimodal AI command bar and background inference platform for Windows 10/11. It separates interactive UI capture (`Kairo.App`) from stateful AI model hosting (`Kairo.Daemon`) over local Named Pipe IPC while sharing strongly typed contracts (`Kairo.Core`), native Win32/WinRT platform adapters (`Kairo.Platform`), and hardware-aware ONNX DirectML/GenAI execution (`Kairo.Inference`).

---

## 1. High-Level Component Architecture

```mermaid
flowchart TB
    subgraph UI["Kairo.App (WPF Floating Command Bar & System Tray)"]
        HK["Global Hotkey (Ctrl+Shift+Space)"]
        CTX["Active Window & Clipboard Capture"]
        SNIP["Drag-to-Snip Overlay + Windows.Media.Ocr"]
        MIC["WinMM 16kHz Mic Recorder"]
        INK["WPF InkCanvas Scratchpad"]
        INSP["Collapsible Telemetry & Policy Inspector"]
    end

    subgraph IPC["Local Named Pipe IPC (\\\\.\\pipe\\Kairo.AI.v1)"]
        PIPE["Line-Delimited JSON-RPC + Streaming Token Frames"]
    end

    subgraph DAEMON["Kairo.Daemon (background process, runs as the signed-in user)"]
        GUARD["PrivacyGuard (PII Regex/Luhn + EN/JA Markers + Neural Tier)"]
        ROUTER["HybridRouter (Hardware, Power, RAM, Privacy, Offline Policy)"]
        PIPE_ENG["KairoPipeline Multimodal Orchestrator"]
        WATCH["Memory Pressure Watchdog (LRU Eviction)"]
        DIAG["Telemetry & Privacy-Safe Diagnostics Exporter"]
    end

    subgraph RUNTIME["Kairo.Inference (Local + Optional Hybrid Runtimes)"]
        GENAI["ONNX Runtime GenAI (DirectML GPU / CPU)\nQwen2.5-1.5B, Qwen3-4B or Phi-4-mini, INT4"]
        ORT["ONNX Runtime (DirectML / CPU)\nResNet-18, Intent Router, Ink CNN, Audio VAD"]
        WHISPER["Whisper.net (Local Offline ASR)\nggml-base.bin (EN + JA)"]
        CLOUD["Optional CloudLlmClient (HTTPS)\nPublic Prompts Only"]
    end

    subgraph WIN["Windows 11 OS & Silicon"]
        DXGI["DXGI GPU/VRAM Probe"]
        PWR["Win32 Power/Battery & RAM Telemetry"]
        DML["DirectML (D3D12) — RTX / Intel / AMD GPU"]
        CPU["x64 Multi-Core CPU"]
    end

    UI --> IPC
    IPC --> PIPE_ENG
    PIPE_ENG --> GUARD
    GUARD --> ROUTER
    ROUTER --> GENAI
    ROUTER --> ORT
    ROUTER --> CLOUD
    MIC --> WHISPER
    GENAI --> DML
    GENAI --> CPU
    ORT --> DML
    ORT --> CPU
    ROUTER --> DXGI
    ROUTER --> PWR
    WATCH --> ORT
    PIPE_ENG --> DIAG
```

---

## 2. Multimodal Request Sequence (Streaming IPC)

```mermaid
sequenceDiagram
    participant U as User
    participant A as Kairo.App (WPF)
    participant P as Kairo.Platform (Win32/WinRT)
    participant D as Kairo.Daemon (Named Pipe)
    participant G as PrivacyGuard & HybridRouter
    participant R as ONNX Runtime (local models)

    U->>A: Press Ctrl+Shift+Space (or Snip / Voice / Ink)
    A->>P: CaptureForeground(), Windows.Media.Ocr, WinMM Mic
    P-->>A: ActiveAppContext + OCR text + Vision/Audio/Ink tensors
    A->>D: JSON-RPC "infer" over \\.\pipe\Kairo.AI.v1
    D->>R: Run fast helper ONNX models (Intent, Vision/Ink/VAD)
    D->>G: Assess PII sensitivity + Hardware/Battery/RAM/Network
    G-->>D: RoutingReceipt (DirectML GPU / CPU INT8 / Cloud)
    D->>R: GenerateAsync() streaming token loop
    loop Every Generated Token
        R-->>D: Token piece
        D-->>A: IPC "__token__" frame
        A-->>U: Live text stream in Command Bar
    end
    D-->>A: IPC "__done__" frame (KairoResponse + Metrics + Receipt)
```

---

## 3. Reusable Module Boundaries

| Project | Target | Responsibility |
|---|---|---|
| `Kairo.Core` | `net8.0` | Zero-Win32 portable contracts, `PrivacyGuard`, `HybridRouter`, `KairoPipeClient`, `TelemetryAndDiagnostics`. |
| `Kairo.Platform` | `net8.0-windows10.0.19041.0` | Win32 foreground window/clipboard, DXGI GPU enumeration, `GetSystemPowerStatus`, `GlobalMemoryStatusEx`, `Windows.Media.Ocr`, screen region capture, WinMM 16 kHz microphone PCM + log-mel DSP, global hotkey & paste-back. |
| `Kairo.Inference` | `net8.0-windows10.0.19041.0` | `ModelCatalog` (signature and SHA-256 check before every load, LRU session eviction), `OnnxHelperEngine`, `LocalSlmEngine` in `Phi3GenAiEngine.cs` (ONNX Runtime GenAI, DirectML + CPU fallback), `LocalRagEngine` (`NativeEpzeroVectorStore` via `epzero_c.dll`, `EpzeroVectorStore` stdio fallback, and DPAPI-encrypted `InMemorySimdVectorStore`), `WhisperAsrEngine`, `CloudLlmClient`, `KairoPipeline`. |
| `Kairo.Daemon` | `net8.0-windows10.0.19041.0` | Named Pipe IPC server for the signed-in user, started by `Launch-Kairo.ps1` or a sign-in task, RAM pressure watchdog. |
| `Kairo.App` | `net8.0-windows10.0.19041.0` | Raycast/Spotlight-style WPF floating bar, full-screen drag-to-snip overlay, system tray icon, InkCanvas drawer, collapsible Inspector. |
| `Kairo.Cli` | `net8.0-windows10.0.19041.0` | Headless CLI (`probe`, `verify`, `ask`, `bench`, `diagnose`) for profiling and CI validation. |

---

## 4. Target Laptop Memory Budget (16 GB Commercial PC)

| Component | Resident Footprint | Lifecycle Policy |
|---|---|---|
| `Kairo.App` (WPF UI) | ~65–95 MB RAM | Always light; no ML weights loaded when Daemon is active. |
| One local LLM at a time | 1.34 GB (Qwen2.5-1.5B), 3.05 GB (Qwen3-4B) or 3.41 GB (Phi-4-mini) of weights, plus KV cache | Lazy-loaded on first prompt; stays warm in Daemon; released after 5 idle minutes or when another app needs the GPU. |
| `Whisper ggml-base.bin` | ~180–260 MB RAM | Lazy-loaded only when Voice is used. |
| `ONNX Helper Sessions` | ~15–90 MB RAM combined | Cached in `ModelCatalog` with LRU eviction when free RAM < 1.8 GB. |
| **Total Steady-State** | About 1.6–4 GB VRAM, depending on the model, + < 0.6 GB RAM | Without a usable GPU the LLM weights are in RAM instead. |

---

## 5. Tiered Local RAG Storage & Sharing Between Processes

`LocalRagEngine` automatically selects the highest-performance local vector store available on the machine:

1. **Tier 1 — Native In-Process C++20 (`NativeEpzeroVectorStore` via `epzero_c.dll`):** Loads Epzero's stable C ABI (`epzero_c.dll`) directly in-process via `NativeLibrary.TryLoad` (checking `KAIRO_EPZERO_DLL`, `AppContext.BaseDirectory\epzero_c.dll`, and the default library search path) with zero Python subprocess overhead. Persists dense HNSW vectors, Okapi BM25 text index, and JSON chunk metadata in `%LOCALAPPDATA%\Kairo\epzero_native_store` using Epzero's crash-safe CRC32C WAL and atomic snapshots, rebuilding source listings directly from `epzero_store_live_labels` + `epzero_store_get_metadata_json` on reopen. Use `scripts\Build-NativeEpzero.ps1` to compile `epzero_c.dll` from a sibling `Epzero` checkout into Kairo's output directories.
2. **Tier 2 — Python Stdio Worker (`EpzeroVectorStore`):** Used automatically if `epzero_c.dll` is not present. Runs `python\epzero_worker.py` over zero-port stdin/stdout JSON-RPC backed by `%LOCALAPPDATA%\Kairo\epzero_store`.
3. **Tier 3 — Built-in SIMD Fallback (`InMemorySimdVectorStore`):** Zero-dependency `Vector<float>` + keyword RRF fallback when neither native `epzero_c.dll` nor Python `epzero` is available. Persists chunks to `%LOCALAPPDATA%\Kairo\rag_index_fallback.dat` encrypted at rest with Windows DPAPI (`DataProtectionScope.CurrentUser`) under a cross-process `Mutex` with atomic `.tmp` replacement, automatically migrating legacy plaintext `rag_index_fallback.json` files on first open.

### Sharing the Python Worker Index Between Processes

When Tier 2 (`EpzeroVectorStore`) is active, the daemon answers questions while the app or CLI indexes files, so several processes share one Epzero store, which allows a single writer. The workers take turns:

1. A worker opens the store under its exclusive lock and keeps it open.
2. Another worker that needs it creates a request file and retries for up to 15 seconds.
3. The holder notices the file between requests, writes a checkpoint and closes the store. The other worker opens it and reads the current contents.

If the store cannot be obtained, the operation fails with a message and nothing changes. The store is never opened without the lock.

### Interrupted document updates

Before editing a source, the writer publishes `_kairo_change.json`. While that marker exists,
readers bypass the cached totals and acquire the store before using the source list. The writer
removes the marker after publishing the updated list. If a process exits early, the next owner
rebuilds the list from per-chunk metadata, including the file fingerprint and indexing time.
Older chunks without a stored fingerprint are reindexed on the next scan.

With Epzero's `retire_ids` option, replacing a shortened file and removing obsolete chunks
share a single journal record. For older releases, the marker records the old tail and a
revision identifier. Recovery removes the tail only when the first new chunk proves that
the replacement committed. Leave the marker in place when moving or restoring the store.

---

## 6. NPU Support Is Not Active

`SiliconEpRouter` contains a provider order for Qualcomm (QNN) and Intel (OpenVINO) NPUs, but no code path uses it, and the project only ships the DirectML build of ONNX Runtime. Every model runs on DirectML or the CPU. Using an NPU would need the matching ONNX Runtime package, models compiled for it, and hardware to test on.
