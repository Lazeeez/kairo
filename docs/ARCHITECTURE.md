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

    subgraph DAEMON["Kairo.Daemon (Windows Background Service)"]
        GUARD["PrivacyGuard (PII Regex/Luhn + EN/JA Markers + Neural Tier)"]
        ROUTER["HybridRouter (Hardware, Power, RAM, Privacy, Offline Policy)"]
        PIPE_ENG["KairoPipeline Multimodal Orchestrator"]
        WATCH["Memory Pressure Watchdog (LRU Eviction)"]
        DIAG["Telemetry & Privacy-Safe Diagnostics Exporter"]
    end

    subgraph RUNTIME["Kairo.Inference (Local + Optional Hybrid Runtimes)"]
        GENAI["ONNX Runtime GenAI (DirectML GPU / CPU)\nPhi-3-mini-4k INT4 AWQ"]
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
    participant R as ONNX DirectML / Phi-3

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
| `Kairo.Inference` | `net8.0-windows10.0.19041.0` | `ModelCatalog` (SHA-256 verification + LRU session eviction), `OnnxHelperEngine`, `Phi3GenAiEngine` (ONNX Runtime GenAI DirectML + CPU fallback), `WhisperAsrEngine`, `CloudLlmClient`, `KairoPipeline`. |
| `Kairo.Daemon` | `net8.0-windows10.0.19041.0` | Windows Service host (`Microsoft.Extensions.Hosting.WindowsServices`), Named Pipe IPC server, RAM pressure watchdog. |
| `Kairo.App` | `net8.0-windows10.0.19041.0` | Raycast/Spotlight-style WPF floating bar, full-screen drag-to-snip overlay, system tray icon, InkCanvas drawer, collapsible Inspector. |
| `Kairo.Cli` | `net8.0-windows10.0.19041.0` | Headless CLI (`probe`, `verify`, `ask`, `bench`, `diagnose`) for profiling and CI validation. |

---

## 4. Target Laptop Memory Budget (16 GB Commercial PC)

| Component | Resident Footprint | Lifecycle Policy |
|---|---|---|
| `Kairo.App` (WPF UI) | ~65–95 MB RAM | Always light; no ML weights loaded when Daemon is active. |
| `Phi-3-mini-4k INT4 AWQ` | ~2.3 GB VRAM (GPU) or ~2.5 GB RAM (CPU) | Lazy-loaded on first prompt; stays warm in Daemon; unloadable under pressure. |
| `Whisper ggml-base.bin` | ~180–260 MB RAM | Lazy-loaded only when Voice is used. |
| `ONNX Helper Sessions` | ~15–90 MB RAM combined | Cached in `ModelCatalog` with LRU eviction when free RAM < 1.8 GB. |
| **Total Steady-State** | **< 2.7 GB VRAM + < 0.6 GB RAM** | Comfortably coexists with VS Code, browser, and Docker on 16–32 GB laptops. |
