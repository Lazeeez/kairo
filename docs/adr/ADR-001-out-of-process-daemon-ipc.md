# ADR-001: Out-of-Process Background Daemon with Named Pipe IPC

## Status
Accepted

## Context
A floating desktop command bar (`Kairo.App`) is toggled open and closed dozens of times per day. Loading a 2.1 GB quantized LLM (`Phi-3-mini-4k-instruct` INT4 DirectML) and ONNX Runtime DirectML GPU sessions directly inside the UI process introduces three operational problems:
1. Cold-start latency (2–5 s) whenever the UI restarts or crashes.
2. GPU/native driver exceptions inside DirectML or Whisper native binaries would crash the user-facing desktop UI.
3. Multiple clients (desktop overlay, CLI profiler, future browser/IDE plugins) cannot share warm model memory.

## Decision
Host all ONNX Runtime, ONNX Runtime GenAI, and Whisper.net inference inside a dedicated background process (`Kairo.Daemon`, installable as a native Windows Service via `Microsoft.Extensions.Hosting.WindowsServices`) exposing a local Named Pipe (`\\.\pipe\Kairo.AI.v1`) with line-delimited JSON-RPC and streaming token frames (`__token__` / `__done__`).

For zero-friction daily usability, `Kairo.App` checks daemon availability with a 250 ms probe and falls back transparently to an in-process `KairoPipeline` if the user double-clicks the app without starting the service.

## Trade-offs
- **Pros:** Crash isolation between native ML runtimes and WPF UI; warm GPU/CPU sessions persist across UI restarts; shared runtime across UI and CLI; background RAM watchdog can evict idle sessions independently.
- **Cons:** Slight serialization overhead (~0.3–1 ms per request) over local named pipes and two binaries to package.
- **Why Named Pipes over Local HTTP/gRPC:** Zero TCP port conflicts, no firewall prompts on corporate Windows machines, and native Windows ACL support for per-user isolation.

## Amendment (December 2026)
The daemon is no longer installed as a Windows Service. A service runs as LocalSystem, while the pipe only admits the account the daemon runs under, so the app could never connect to it. It also gave the model runtime full system rights. `packaging/install-service.ps1` now registers a task that starts the daemon at sign-in, as the user. The model named above has since been replaced by Qwen2.5-1.5B, Qwen3-4B and Phi-4-mini.
