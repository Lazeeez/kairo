# Hardware Profiling & Benchmark Report

All measurements below were collected natively on Windows 11 using `kairo bench` (`Microsoft.ML.OnnxRuntime.DirectML` + `Microsoft.ML.OnnxRuntimeGenAI.DirectML`) and `python/benchmark_and_charts.py`.

## Test Hardware

| Spec | Value |
|---|---|
| **OS** | Microsoft Windows 11 (`10.0.26300.0`, x64) |
| **CPU** | 13th Gen Intel Core i5-13420H (12 logical threads) |
| **GPU** | NVIDIA GeForce RTX 4050 Laptop GPU (5,920 MB Dedicated VRAM, DirectML D3D12) |
| **System RAM** | 31.7 GB (32,472 MB) |
| **Power State** | AC Power (80% battery, Battery Saver Off) |
| **Built-in Windows OCR Packs** | `en-GB`, `en-US`, `ja` |

---

## 1. Dual-SLM Local LLM Tiers: Qwen2.5-1.5B (Fast) vs. Phi-4-mini 3.8B (Smart) vs. CPU

![Dual-SLM DirectML Performance](assets/phi3_directml_performance.png)

| Tier / Model | Execution Provider | Task | TTFT (ms) | Decode Speed (tok/s) | Total Latency (ms) |
|---|---|---|---:|---:|---:|
| **⚡ Fast: Qwen2.5-1.5B INT4** (1.34 GB) | `DmlExecutionProvider` (RTX 4050) | Bullet Summary | 149.2 | **93.7 tok/s** | 683.0 |
| **⚡ Fast: Qwen2.5-1.5B INT4** (1.34 GB) | `DmlExecutionProvider` (RTX 4050) | C# Code Gen | **133.4** | **103.7 tok/s** | 1,049.8 |
| **⚡ Fast: Qwen2.5-1.5B INT4** (1.34 GB) | `DmlExecutionProvider` (RTX 4050) | EN → JA Translation | 134.1 | **90.5 tok/s** | **554.1** |
| **🧠 Smart: Phi-4-mini 3.8B INT4** (3.41 GB) | `DmlExecutionProvider` (RTX 4050) | Bullet Summary | 212.8 | **57.4 tok/s** | 1,866.9 |
| **🧠 Smart: Phi-4-mini 3.8B INT4** (3.41 GB) | `DmlExecutionProvider` (RTX 4050) | C# Code Gen | **188.0** | **55.7 tok/s** | 1,461.9 |
| **🧠 Smart: Phi-4-mini 3.8B INT4** (3.41 GB) | `DmlExecutionProvider` (RTX 4050) | EN → JA Keigo | 193.2 | **51.5 tok/s** | **834.2** |
| **CPU Baseline: Qwen2.5-1.5B INT4** | `CPUExecutionProvider` (i5-13420H) | Bullet Summary | 628.1 | 8.0 tok/s | 6,489.3 |

### Key Findings — Tiered Routing & DirectML Graph Capture
- **12.0× average decode speedup** on Fast Tier (**95.9 tok/s mean, 103.7 tok/s peak** on RTX 4050 DirectML vs. **8.0 tok/s** on CPU) and **4.5× lower TTFT** (**139 ms** vs. **628 ms**).
- **Tiered Quality vs. Speed Trade-off:** `Qwen2.5-1.5B` delivers sub-second responses (~0.55–1.05 s total) using only ~1.6 GB VRAM, while `Phi-4-mini 3.8B` (Microsoft 2025, `o200k` multilingual tokenizer, GQA) delivers noticeably sharper C# code and natural business Japanese keigo at **55+ tok/s** (~0.83–1.87 s total). Kairo's `LocalSlmEngine` enforces exclusive VRAM residency so switching tiers stays safely inside a 6 GB laptop GPU.
- **DirectML Graph-Capture Engineering Note:** Earlier testing with `Phi-3.5-mini-instruct` (128K LongRoPE) revealed that `onnxruntime-genai`'s DML graph capture rejects LongRoPE `If` control-flow nodes and silently degrades to 3.3 tok/s CPU fallback. Both `Qwen2.5-1.5B` and `Phi-4-mini` use pure `GroupQueryAttention` + `MatMulNBits` + `RotaryEmbedding` with **zero `If`/`Loop` nodes**, enabling full DirectML graph capture.

---

## 2. Auxiliary Multimodal ONNX Models: CPU FP32 vs. CPU INT8 vs. DirectML GPU

![ONNX Execution Provider Comparison](assets/ep_latency_comparison.png)

| Model | Precision | Provider | Size (MB) | Mean (ms) | P50 (ms) | P95 (ms) | SLO Budget | Result |
|---|---|---|---:|---:|---:|---:|---:|:---:|
| `intent-router-fp32` | FP32 | `CPUExecutionProvider` | 1.26 | 0.41 | 0.38 | 0.63 | 20.0 ms | PASS |
| `intent-router-int8` | INT8 | `CPUExecutionProvider` | **0.41** | **0.40** | 0.40 | **0.41** | 12.0 ms | PASS |
| `intent-router-fp32` | FP32 | `DmlExecutionProvider` | 1.26 | 1.50 | 1.44 | 1.76 | 20.0 ms | PASS |
| `ink-gesture-fp32` | FP32 | `CPUExecutionProvider` | 0.66 | **0.07** | **0.07** | **0.09** | 10.0 ms | PASS |
| `ink-gesture-int8` | INT8 | `CPUExecutionProvider` | **0.17** | 0.23 | 0.22 | 0.32 | 6.0 ms | PASS |
| `ink-gesture-fp32` | FP32 | `DmlExecutionProvider` | 0.66 | 0.45 | 0.42 | 0.58 | 10.0 ms | PASS |
| `audio-vad-fp32` | FP32 | `CPUExecutionProvider` | 0.09 | **0.04** | **0.04** | **0.05** | 8.0 ms | PASS |
| `audio-vad-int8` | INT8 | `CPUExecutionProvider` | **0.03** | 0.09 | 0.09 | 0.09 | 5.0 ms | PASS |
| `vision-resnet18-fp32` | FP32 | `CPUExecutionProvider` | 44.58 | 18.23 | 10.46 | 48.66 | 50.0 ms | PASS |
| `vision-resnet18-int8` | INT8 | `CPUExecutionProvider` | **11.20** | **13.56** | 11.99 | **18.74** | 40.0 ms | PASS |
| `vision-resnet18-fp32` | FP32 | `DmlExecutionProvider` | 44.58 | 16.87 | 15.43 | 20.76 | 50.0 ms | PASS |

### Key Hardware Crossover Insights
1. **Small Classifiers Belong on CPU:** For `< 2 MB` models (`intent-router`, `ink-gesture`, `audio-vad`), CPU beats DirectML GPU by **4×–6×** (`0.41 ms` vs. `1.76 ms` P95) because D3D12 command submission and host↔GPU sync overhead dominates tiny graphs.
2. **INT8 Quantization Cuts Size 4× & Eliminates CPU Tail Spikes:** Quantizing ResNet-18 from FP32 (`44.58 MB`) to INT8 (`11.20 MB`) reduces model size by **3.98×** while preserving **`0.9937` logit cosine similarity** and cutting CPU P95 tail latency from `48.66 ms` down to **`18.74 ms`**—making it ideal for Battery Saver and CPU-only laptops.

![Quantization Footprint](assets/quantization_footprint.png)


---

## v4.0 Epzero C++20 Hybrid Vector Search Benchmark (`i5-13420H / AVX2`, 384-dim)

Measured via `python python/benchmark_epzero_rag.py` comparing exact BLAS cosine scan vs. **Epzero 1.4.0 C++20 AVX2 HNSW** (`recall=0.95`, `k=10`, 100 queries):

| Indexed Chunks (384-dim) | Flat BLAS Scan P95 | Epzero C++20 AVX2 HNSW P95 | Mean Speedup | Recall@10 | Build Time |
|---:|---:|---:|---:|---:|---:|
| 500 | 0.017 ms | 0.041 ms | 0.70× *(L2 cache crossover)* | 91.0% | 243.8 ms |
| 2,500 | 0.136 ms | **0.061 ms** | **2.02×** | 87.8% | 2.19 s |
| 10,000 | 0.347 ms | **0.214 ms** | **1.31×** | **94.2%** | 3.08 s |
| 25,000 | 0.906 ms | **0.624 ms** | **1.43×** | **94.3%** | 7.64 s |

![Epzero C++20 RAG Benchmark](assets/epzero_rag_benchmark.png)

---

## v4.0 Multi-Turn Persistent KV-Cache Benchmark (`kairo bench-kv`)

Measured on `qwen2.5-1.5b-int4-dml` (Intel i5-13420H + RTX 4050 6GB). In `onnxruntime-genai 0.14.1`, continuous decoding (`Generator.RewindTo()` + `AppendTokenSequences()`) is supported on `CPUExecutionProvider` (Battery-Saver / non-GPU fallback) while `DmlExecutionProvider` requires recreating the `Generator` per turn:

| Scenario | Provider | Prefill Tokens | Measured TTFT | Decode Speed | KV-Cache Hit |
|---|---|---:|---:|---:|:---:|
| Turn 1 (Long Context, DirectML) | `DmlExecutionProvider` | 903 | **359.3 ms** *(28.3× vs CPU)* | **91.2 tok/s** | N/A |
| Turn 1 Cold (Long Context, CPU) | `CPUExecutionProvider` | 903 | 10,153.9 ms | 7.7 tok/s | No |
| Turn 2 Follow-Up **Without** KV-Cache (CPU) | `CPUExecutionProvider` | 317 | 3,477.2 ms | 8.1 tok/s | No |
| Turn 2 Follow-Up **With** `RewindTo()` KV-Cache (CPU) | `CPUExecutionProvider` | **18 delta** | **406.1 ms (8.56× faster!)** | 7.7 tok/s | **Yes** |
