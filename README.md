# Kairo — Local-First Multimodal AI Command Bar for Windows (v4.1)

[日本語 README](README.ja.md) | [Interactive Showcase Report (HTML)](docs/KAIRO_SHOWCASE_REPORT.html) | [Architecture](docs/ARCHITECTURE.md) | [Benchmarks](docs/BENCHMARKS.md) | [Quality Eval](docs/EVALUATION.md) | [Privacy & Security](docs/PRIVACY_SECURITY.md)

**Kairo** is a fast, privacy-first Windows 11 desktop AI assistant inspired by Spotlight and Raycast — powered by **ONNX Runtime + DirectML**, tiered **Qwen2.5-1.5B (Fast, up to 106.1 tok/s)**, **Qwen3-4B (Smart, 2025 flagship, 44.6 tok/s + `/think`)**, & **Phi-4-mini 3.8B (55+ tok/s)** local SLMs, **[Epzero](https://epzero.dev) C++20 hybrid vector search (AVX2 HNSW + BM25 + CRC32C WAL)**, **local Whisper ASR**, and **Windows 11 built-in OCR (EN/JA)**. Press **`Ctrl+Shift+Space`** from any app to query indexed PDFs/code/meetings, summarize clipboard text, explain stack traces, translate English ↔ Japanese, dictate by voice, snip any screen region, or sketch pen gestures — **100% locally offline on a 6 GB laptop GPU**.

---

## Highlights

- **Consumer-First Floating Command Bar (`Kairo.App`, WPF):**
  - Global remappable hotkey (**`Ctrl+Shift+Space`** / `Alt+Space` / `Ctrl+Alt+K` with Win32 conflict detection), system tray resident mode, and **Start with Windows** toggle.
  - **Custom `/` Slash Commands + Visual Slash Command Studio:** 10 built-in commands (`/jp`, `/en`, `/fix`, `/pr`, `/email`, `/tldr`, `/tasks`, `/csv`, `/ics`, `/meeting`) with fuzzy autocomplete and an in-app **Slash Command Studio** to create, edit, and delete commands (`%LOCALAPPDATA%\Kairo\commands.json`).
  - **Safe Human-in-the-Loop Quick Actions:** 1-click preview & approve strip to export Markdown tables to `.csv`, generate RFC 5545 calendar `.ics` invites, save `.md` notes, or open code snippets in your editor.
  - **Windows UI Automation + Non-Destructive `Ctrl+C` Fallback** auto-captures highlighted text across apps; renders **Markdown pipe tables, clickable links, and syntax-colored code blocks with per-block Copy buttons**; maintains **persistent KV-cache multi-turn threads** and searchable local **History**.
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
  - **Multi-Silicon EP Plugin Router (`SiliconEpRouter`):** Extensible chain (`QnnExecutionProvider` ARM64 NPU → `OpenVINOExecutionProvider` Intel NPU → `DmlExecutionProvider` GPU → `CPUExecutionProvider`).
  - **ECDSA P-256 Cryptographically Signed Manifest** (v3.0.0, **17 models**), SHA-256 verification, in-app **Model Manager**, atomic manifest rollback, and MSIX + AppInstaller packaging.
  - **Privacy & Prompt-Injection Shield (`PrivacyGuard` + `mBERT Multilingual NER ONNX`):** Redacts SSNs, Luhn credit cards, **Japanese MyNumber (check-digit validated)**, Japanese postal codes, API keys/AWS tokens, emails, phones, EN/JA confidentiality markers, unstructured `PER`/`LOC` entities via mBERT NER, and flags prompt-injection payloads.

---

## Real Measured Performance (Intel i5-13420H + NVIDIA RTX 4050 Laptop GPU)

| Workload | Runtime / Provider | Measured Speed / Latency | Notes |
|---|---|---:|---|
| **⚡ Fast Tier: Qwen2.5-1.5B INT4** | `DmlExecutionProvider` (RTX 4050) | **95.9 tok/s (106.1 peak)** · **139 ms TTFT** | **12.0× faster** than CPU (`8.0 tok/s`, `628 ms TTFT`); full reply in ~0.6 s |
| **🧠 Smart Tier: Qwen3-4B INT4 (2025)** | `DmlExecutionProvider` (RTX 4050) | **44.6 tok/s** · **3.05 GB INT4** | Zero `If`/`Loop` DirectML Graph Capture; instant answer + opt-in `/think` reasoning |
| **🔬 Alt Smart: Phi-4-mini 3.8B INT4** | `DmlExecutionProvider` (RTX 4050) | **54.9 tok/s (57.4 peak)** · **198 ms TTFT** | Microsoft 3.8B (`o200k` EN/JA + strong C# coding) |
| **ResNet-18 Vision** | `DmlExecutionProvider` (RTX 4050) | **20.8 ms P95** (`44.6 MB`) | Tight P50→P95 latency stability |
| **ResNet-18 Vision (INT8)** | `CPUExecutionProvider` (i5-13420H) | **18.7 ms P95** (`11.2 MB`) | **4× smaller** than FP32 (`0.9937` cosine sim) |
| **Intent & Privacy Router (INT8)** | `CPUExecutionProvider` (i5-13420H) | **0.41 ms P95** (`0.41 MB`) | **4.3× faster** on CPU than GPU due to launch overhead |
| **Ink Gesture CNN** | `CPUExecutionProvider` (i5-13420H) | **0.09 ms P95** (`0.66 MB`) | Sub-millisecond stylus feedback |
| **Epzero C++20 Hybrid Vector DB (25K chunks)** | AVX2 SIMD HNSW + BM25 + WAL | **0.62 ms P95** (**94.3% R@10**) | Crash-safe CRC32C WAL; 1.4–2.0× faster than BLAS scan |
| **CPU/Battery Multi-Turn KV-Cache (`RewindTo`)** | `CPUExecutionProvider` (i5-13420H) | **406 ms TTFT** (**8.56× faster**) | Drops follow-up TTFT from 3,477 ms → 406 ms on battery |

![Phi-3 DirectML Performance](docs/assets/phi3_directml_performance.png)
![Epzero C++20 RAG Benchmark](docs/assets/epzero_rag_benchmark.png)

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the complete profiling methodology, hardware crossover analysis, and charts.

---

## Quick Start

### 1. One-Command First-Run Setup
Installs `epzero` C++20 + Python tooling, provisions & ECDSA-signs all **18 local models** (`Qwen2.5-1.5B`, `Qwen3-4B`, `Phi-4-mini`, `Whisper Base`, `Silero VAD v5`, `CLIP ViT-B/32`, `mBERT NER`, `ViT-GPT2`, `Multilingual E5-Small`, and helper ONNX classifiers), builds Release, and runs tests:

```powershell
.\Setup-Kairo.ps1
```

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
pytest python/test_regression.py -v
```

### 4. Optional: Install as a Windows Background Service
```powershell
# Run from an elevated PowerShell prompt
.\packaging\install-service.ps1
```

---

## Architecture & Engineering Docs

- [System Architecture & Memory Budget](docs/ARCHITECTURE.md)
- [Hardware Benchmarks & DirectML Crossover Report](docs/BENCHMARKS.md)
- [End-to-End Quality vs. Speed Evaluation (Qwen2.5-1.5B vs. Phi-4-mini)](docs/EVALUATION.md)
- [Privacy & Security Review (STRIDE Threat Model)](docs/PRIVACY_SECURITY.md)
- Architecture Decision Records:
  - [ADR-001: Out-of-Process Background Daemon & Named Pipe IPC](docs/adr/ADR-001-out-of-process-daemon-ipc.md)
  - [ADR-002: ONNX Runtime + DirectML Abstraction Layer](docs/adr/ADR-002-onnx-directml-abstraction.md)
  - [ADR-003: Privacy-First Hybrid Local/Cloud Routing](docs/adr/ADR-003-hybrid-privacy-routing.md)
  - [ADR-004: INT4/INT8 Quantization & LRU Session Eviction](docs/adr/ADR-004-quantization-and-memory-budget.md)
  - [ADR-005: Model Versioning, SHA-256 Integrity & Diagnostics](docs/adr/ADR-005-model-versioning-and-diagnostics.md)
  - [ADR-006: Epzero C++20 Hybrid Vector Store & Game-Aware Idle VRAM Reclamation](docs/adr/006-epzero-vector-store-and-idle-vram.md)
