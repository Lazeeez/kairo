# ADR-002: ONNX Runtime + DirectML as Hardware Abstraction Layer

## Status
Accepted

## Context
Windows PCs span NVIDIA discrete GPUs (CUDA), Intel Arc/UHD integrated GPUs (OpenVINO), AMD Radeon GPUs (ROCm/DirectX), and emerging NPUs (Intel AI Boost, Qualcomm Hexagon). Targeting vendor-specific runtimes such as CUDA or TensorRT would lock Kairo to a single silicon vendor and inflate installer size with multi-gigabyte driver redistributables.

## Decision
Standardize on **ONNX Runtime + DirectML (`Microsoft.ML.OnnxRuntime.DirectML` and `Microsoft.ML.OnnxRuntimeGenAI.DirectML`)** as the primary GPU acceleration layer, with deterministic fallback to **`CPUExecutionProvider`** (tuned thread count, INT8 quantized models).

Hardware discovery uses native Win32 **DXGI (`CreateDXGIFactory1` / `IDXGIAdapter1::GetDesc1`)** to detect non-software hardware GPUs, vendor IDs, and dedicated VRAM without WMI latency.

## Trade-offs
- **Pros:** Single binary runs accelerated on any DirectX 12 GPU (NVIDIA, Intel, AMD) on Windows 10/11; seamless fallback to CPU when GPU is unavailable, under memory pressure, or conserving battery.
- **Cons:** DirectML can trail hand-tuned CUDA kernels by 10–25% on NVIDIA-only hardware, very small neural networks (<2 MB classifiers) incur D3D12 command-list launch overhead that makes CPU faster, and DirectML graph capture (`ep.dml.enable_graph_capture`) rejects ONNX models containing dynamic `If` control-flow nodes (observed directly during evaluation of Phi-3.5-mini 128K LongRoPE, which degraded to CPU fallback).
- **Mitigation:** Kairo selects the graph-capture-compatible `Phi-3-mini-4k-instruct` DirectML INT4 AWQ export for full GPU acceleration, routes heavy vision (`vision-resnet18`) to DirectML GPU, and keeps sub-2 ms classifiers (`intent-router`, `ink-gesture`, `audio-vad`) on CPU.

> **Note:** This record names the Phi-3 model used at the time. Kairo now ships Qwen2.5-1.5B, Qwen3-4B and Phi-4-mini. The decision itself still stands.
