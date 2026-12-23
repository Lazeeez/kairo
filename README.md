# Kairo — Local-First Multimodal AI Command Bar for Windows (v4.1)

[日本語 README](README.ja.md) | [Interactive Showcase Report (HTML)](docs/KAIRO_SHOWCASE_REPORT.html) | [Architecture](docs/ARCHITECTURE.md) | [Benchmarks](docs/BENCHMARKS.md) | [Quality Eval](docs/EVALUATION.md) | [Privacy & Security](docs/PRIVACY_SECURITY.md)

**Kairo** is a fast, privacy-first Windows 11 desktop AI assistant inspired by Spotlight and Raycast — powered by **ONNX Runtime + DirectML**, tiered **Qwen2.5-1.5B (Fast, about 92 tok/s)**, **Qwen3-4B (Smart, about 48 tok/s, optional `/think`)** and **Phi-4-mini 3.8B (about 55 tok/s)** local SLMs, **[Epzero](https://epzero.dev) C++20 hybrid vector search (AVX2 HNSW + BM25 + CRC32C WAL)**, **local Whisper ASR**, and **Windows 11 built-in OCR (EN/JA)**. Press **`Ctrl+Shift+Space`** from any app to query indexed PDFs/code/meetings, summarize clipboard text, explain stack traces, translate English ↔ Japanese, dictate by voice, snip any screen region, or sketch pen gestures. Everything runs locally on a 6 GB laptop GPU. A question leaves the PC only if you turn on cloud escalation, which is off by default.

---

## Highlights

- **Consumer-First Floating Command Bar (`Kairo.App`, WPF):**
  - Global remappable hotkey (**`Ctrl+Shift+Space`** / `Alt+Space` / `Ctrl+Alt+K` with Win32 conflict detection), system tray resident mode, and **Start with Windows** toggle.
  - **Custom `/` Slash Commands + Visual Slash Command Studio:** 10 built-in commands (`/jp`, `/en`, `/fix`, `/pr`, `/email`, `/tldr`, `/tasks`, `/csv`, `/ics`, `/meeting`) with fuzzy autocomplete and an in-app **Slash Command Studio** to create, edit, and delete commands (`%LOCALAPPDATA%\Kairo\commands.json`).
  - **Safe Human-in-the-Loop Quick Actions:** 1-click preview & approve strip to export Markdown tables to `.csv`, generate RFC 5545 calendar `.ics` invites, save `.md` notes, or open code snippets in your editor.
  - **Windows UI Automation + Non-Destructive `Ctrl+C` Fallback** auto-captures highlighted text across apps; renders **Markdown pipe tables, clickable links, and syntax-colored code blocks with per-block Copy buttons**; keeps **multi-turn threads** (on CPU they reuse the KV-cache; on DirectML each turn is processed again in full) and searchable local **History**.
- **Private Local Meeting Copilot (`🎙 Meet`) with Dual-Channel Speaker Separation:**
  - Captures **Windows system audio (`[Meeting]`, WASAPI Loopback)** and **local microphone (`[You]`)** on **independent channels** with 330 ms pre-roll + 750 ms speech-pause utterance endpointing → **Silero VAD v5 ONNX** → **Whisper (`ggml-base.bin`, EN/JA)** → live *"What did I miss?"*, summaries, action items, `.md` export, and **1-click Index to Epzero** with zero cloud meeting bots.
- **Epzero C++20 Hybrid Vector DB & Local Knowledge Base (`📄 KB`):**
  - Powered by **[Epzero 1.4.0](https://epzero.dev)** (built from scratch in C++20) over a zero-port local stdio JSON-RPC bridge: **AVX2 SIMD HNSW + native BM25 Hybrid RRF + crash-safe CRC32C WAL** (with automatic `System.Numerics.Vector<float>` SIMD fallback).
  - Drop PDFs (`PdfPig`), Markdown, code, or folders onto Kairo → **SHA-256 incremental indexing** (skips unchanged files) + **`FileSystemWatcher` live auto-sync** + **Multilingual E5-Small QUInt8 ONNX** (384-dim EN/JA) + dedicated **Knowledge Base Manager UI** with live Hybrid/Dense/Keyword test search.
- **True Pretrained Multimodal Input:**
  - **Screen Snip + Local OCR + CLIP + ViT-GPT2 VLM:** Drag-select any screen region → extracts English/Japanese text via **`Windows.Media.Ocr`**, semantic visual tags via **CLIP ViT-B/32 QUInt8**, and generative visual captions via **ViT-GPT2 QUInt8**.
  - **Hands-Free Local Voice Dictation:** Real WinMM 16 kHz mic capture with live audio meter, rolling partial captions, and **Silero VAD v5** auto-stop silence end-pointing → **Whisper (`ggml-base.bin`)**.
  - **Pen / Ink Scratchpad:** Built-in WPF `InkCanvas` analyzed by both fast **Ink Gesture CNN** and **CLIP ViT-B/32** visual semantics.
- **Systems-Grade Windows Hardening (`Kairo.Daemon` + `Kairo.Inference`):**
  - **Game- & App-Aware Idle VRAM Reclamation:** Detects Direct3D fullscreen games/apps (`SHQueryUserNotificationState`), external DXGI VRAM contention (`< 900 MB` free), and 5-minute idle periods to automatically release 1.3–3.4 GB GPU SLM VRAM cleanly (ETW Event ID 9).
  - **Per-User SID ACL Named Pipe IPC** (`\\.\pipe\Kairo.AI.v1`) with streaming token frames, explicit mid-generation GPU **`cancel` propagation**, **Windows ETW (`EventSource`)** tracing (`Kairo-OnDeviceAI-Runtime`), bundled **Windows Performance Recorder profile (`packaging/Kairo.wprp`)**, and live **Throughput/Thermal Sparklines** in the Inspector.
  - **Live DXGI Free-VRAM + NVIDIA NVML Thermal/Power Budgeting:** Reads real GPU °C/Watts (`nvml.dll`) and live free VRAM (`IDXGIAdapter3::QueryVideoMemoryInfo`) with **sticky-tier** and **thermal protection hysteresis** (`>=82°C` Fast cap, `>=88°C` CPU fallback).
  - **Execution providers:** DirectML GPU, with CPU as the fallback. NPUs are not supported yet: `SiliconEpRouter` sketches a QNN → OpenVINO → DirectML → CPU chain, but nothing calls it and it has not been tested on NPU hardware.
  - **ECDSA P-256 Signed Manifest** (v4.1.0, **18 models**): every model file is checked against its SHA-256 hash before it is loaded, and the release key is compiled into Kairo. In-app **Model Manager**, atomic manifest rollback, and MSIX + AppInstaller packaging.
  - **Privacy & Prompt-Injection Shield (`PrivacyGuard` + `mBERT Multilingual NER ONNX`):** Redacts SSNs, Luhn credit cards, **Japanese MyNumber (check-digit validated)**, Japanese postal codes, API keys/AWS tokens, emails, phones, EN/JA confidentiality markers, unstructured `PER`/`LOC` entities via mBERT NER, and flags prompt-injection payloads. These are pattern and model checks, so they miss some cases: see [what they do not catch](docs/PRIVACY_SECURITY.md).

---

## Real Measured Performance (Intel i5-13420H + NVIDIA RTX 4050 Laptop GPU)

| Workload | Runtime / Provider | Measured Speed / Latency | Notes |
|---|---|---:|---|
| **⚡ Fast Tier: Qwen2.5-1.5B INT4** | `DmlExecutionProvider` (RTX 4050) | **91.9 tok/s (107.1 peak)** · **181 ms TTFT** | About **12× faster** than CPU (`7.9 tok/s`, `710 ms TTFT`) |
| **🧠 Smart Tier: Qwen3-4B INT4 (2025)** | `DmlExecutionProvider` (RTX 4050) | **47.9 tok/s** · **439 ms TTFT** | 3.05 GB. Best of the three on a [small 8-prompt check](docs/EVALUATION.md); opt-in `/think` reasoning |
| **🔬 Alt Smart: Phi-4-mini 3.8B INT4** | `DmlExecutionProvider` (RTX 4050) | **55.1 tok/s (58.7 peak)** · **398 ms TTFT** | Microsoft 3.8B, 3.41 GB |
| **ResNet-18 Vision** | `DmlExecutionProvider` (RTX 4050) | **17.7 ms P95** (`44.6 MB`) | |
| **ResNet-18 Vision (INT8)** | `CPUExecutionProvider` (i5-13420H) | **17.1 ms P95** (`11.2 MB`) | **4× smaller** than FP32 (`0.9937` cosine sim) |
| **Intent & Privacy Router (FP32)** | `CPUExecutionProvider` (i5-13420H) | **0.41 ms P95** (`1.26 MB`) | **4.4× faster** on CPU than GPU. Estimates sensitivity and complexity. Intent now comes from rules and examples, [80% right](docs/EVALUATION.md#intent-router) on 80 held-out prompts |
| **Ink Gesture CNN** | `CPUExecutionProvider` (i5-13420H) | **0.19 ms P95** (`0.66 MB`) | Sub-millisecond stylus feedback |
| **Epzero C++20 Hybrid Vector DB (25K chunks)** | AVX2 SIMD HNSW + BM25 + WAL | **2.9 ms P95** (**99.0% R@10**) | Index only, on random vectors, with the settings Kairo uses. Quality on real documents is not measured |
| **CPU/Battery Multi-Turn KV-Cache (`RewindTo`)** | `CPUExecutionProvider` (i5-13420H) | **424 ms TTFT** (**8.0× faster**) | CPU only: the same follow-up took 3,396 ms without the cache. DirectML does not support it |

![DirectML decode speed by model](docs/assets/phi3_directml_performance.png)
![Epzero C++20 RAG Benchmark](docs/assets/epzero_rag_benchmark.png)

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the complete profiling methodology, hardware crossover analysis, and charts.

---

## Quick Start

### 1. One-Command First-Run Setup
Installs `epzero` C++20 + Python tooling, downloads or trains all **18 local models** and checks the third-party ones against pinned hashes (`Qwen2.5-1.5B`, `Qwen3-4B`, `Phi-4-mini`, `Whisper Base`, `Silero VAD v5`, `CLIP ViT-B/32`, `mBERT NER`, `ViT-GPT2`, `Multilingual E5-Small`, and helper ONNX classifiers), signs the catalog with a key made on your PC, builds Release, and runs tests:

```powershell
.\Setup-Kairo.ps1
```

Setup also runs `kairo trust-key models\manifest_pubkey.local.pem` once, because Kairo refuses models that are signed by neither the release key nor a key you trusted on this PC. If you rebuild the models by hand, run that command yourself.

### 2. Launch Kairo Daily Driver
```powershell
.\Launch-Kairo.ps1
```
- **`Ctrl+Shift+Space`**: Summon/hide the floating Kairo command bar from any Windows app.
- **`Ctrl+Shift+J`**: Instant in-place EN ↔ JA translation of highlighted text in any app.
- Click **Inspector** to view live NVML thermals, DXGI VRAM, fullscreen/game state, Epzero backend health, throughput sparklines, and `/ Studio`.

### 3. Developer CLI & Tests
```powershell
# Probe local Windows GPU (DXGI), NVML thermals, Fullscreen state, RAM, Battery, and OCR packs
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\kairo.exe probe

# Verify ECDSA P-256 signature & SHA-256 integrity of all 18 signed models
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\kairo.exe verify

# Run streaming local inference (--fast Qwen2.5-1.5B | --smart Qwen3-4B | --phi4 Phi-4-mini)
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\kairo.exe ask --smart "Explain Named Pipes vs TCP on Windows in 3 bullets"

# Run full DirectML vs CPU hardware & KV-cache benchmarks
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\kairo.exe bench --out eval\results\csharp_directml_bench.json
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\kairo.exe bench-kv

# Inspect Epzero C++20 HNSW+BM25+WAL vector store health & indexed sources
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\kairo.exe rag-health
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\kairo.exe rag-ingest docs\ARCHITECTURE.md
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\kairo.exe rag-ask "How does Kairo manage VRAM and thermals?"

# Profile with Windows Performance Recorder (WPA ETW)
wpr -start packaging\Kairo.wprp!KairoOnDeviceAI -filemode

# Export a privacy-scrubbed diagnostic support bundle (.zip)
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\kairo.exe diagnose

# Run automated C# (xUnit) & Python (pytest) test suites
dotnet test Kairo.sln -c Release
pytest python -v
```

### 4. Optional: Start the Daemon When You Sign In
```powershell
# Adds a scheduled task that runs as you. No administrator rights needed.
.\packaging\install-service.ps1

# Removes it
.\packaging\uninstall-service.ps1
```
Earlier versions installed a Windows service, which Kairo could never connect to. If you have it, run `uninstall-service.ps1` as administrator first.

---

## Translation & History

- **Translations go to the Smart model**, whether you use the `EN ↔ JA` preset, `/jp`, or type "put this into Japanese". If the Fast model has to answer (battery, low VRAM, a hot GPU, or no Smart model installed), Kairo warns you: in tests it answered in the wrong language.
- **History is encrypted** with Windows DPAPI for your Windows account. See the [limits](docs/PRIVACY_SECURITY.md#3-known-limits).

---

## Architecture & Engineering Docs

- [System Architecture & Memory Budget](docs/ARCHITECTURE.md)
- [Hardware Benchmarks & DirectML Crossover Report](docs/BENCHMARKS.md)
- [End-to-End Quality vs. Speed Evaluation (three local models, intent router)](docs/EVALUATION.md)
- [Privacy & Security Review (STRIDE Threat Model)](docs/PRIVACY_SECURITY.md)
- Architecture Decision Records:
  - [ADR-001: Out-of-Process Background Daemon & Named Pipe IPC](docs/adr/ADR-001-out-of-process-daemon-ipc.md)
  - [ADR-002: ONNX Runtime + DirectML Abstraction Layer](docs/adr/ADR-002-onnx-directml-abstraction.md)
  - [ADR-003: Privacy-First Hybrid Local/Cloud Routing](docs/adr/ADR-003-hybrid-privacy-routing.md)
  - [ADR-004: INT4/INT8 Quantization & LRU Session Eviction](docs/adr/ADR-004-quantization-and-memory-budget.md)
  - [ADR-005: Model Versioning, SHA-256 Integrity & Diagnostics](docs/adr/ADR-005-model-versioning-and-diagnostics.md)
  - [ADR-006: Epzero C++20 Hybrid Vector Store & Game-Aware Idle VRAM Reclamation](docs/adr/006-epzero-vector-store-and-idle-vram.md)

## License

[MIT](LICENSE)
