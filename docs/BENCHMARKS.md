# Hardware Profiling & Benchmark Report

All measurements below were collected natively on Windows 11 using `kairo bench` (`Microsoft.ML.OnnxRuntime.DirectML` + `Microsoft.ML.OnnxRuntimeGenAI.DirectML`) and `python/benchmark_and_charts.py` on 23 December 2026. Each figure is from one run on one laptop.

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

## 1. Local language models on DirectML and CPU

![Decode speed and time to first token](assets/phi3_directml_performance.png)

| Tier / Model | Execution Provider | Task | TTFT (ms) | Decode Speed (tok/s) | Total Latency (ms) |
|---|---|---|---:|---:|---:|
| **Fast (Qwen2.5-1.5B)** INT4 | `DmlExecutionProvider` | Bullet Summary | 186.6 | 98.9 | 874.0 |
| **Fast (Qwen2.5-1.5B)** INT4 | `DmlExecutionProvider` | C# Code Gen | 175.4 | 107.1 | 1,062.7 |
| **Fast (Qwen2.5-1.5B)** INT4 | `DmlExecutionProvider` | EN → JA | 180.4 | 69.8 | 438.2 |
| **CPU Baseline (Qwen2.5-1.5B)** INT4 | `CPUExecutionProvider` | Bullet Summary (CPU) | 709.7 | 7.9 | 6,635.6 |
| **Smart (Qwen3-4B)** INT4 | `DmlExecutionProvider` | Bullet Summary | 446.4 | 50.1 | 1,543.5 |
| **Smart (Qwen3-4B)** INT4 | `DmlExecutionProvider` | C# Code Gen | 434.1 | 49.2 | 1,368.1 |
| **Smart (Qwen3-4B)** INT4 | `DmlExecutionProvider` | EN → JA | 437.4 | 44.4 | 1,046.2 |
| **Alt Smart (Phi-4-mini 3.8B)** INT4 | `DmlExecutionProvider` | Bullet Summary | 408.4 | 57.1 | 2,002.2 |
| **Alt Smart (Phi-4-mini 3.8B)** INT4 | `DmlExecutionProvider` | C# Code Gen | 396.2 | 58.7 | 2,015.5 |
| **Alt Smart (Phi-4-mini 3.8B)** INT4 | `DmlExecutionProvider` | EN → JA | 389.2 | 49.5 | 975.2 |

- **The Fast model decodes about 12 times faster on the GPU** (91.9 tok/s on average, 107.1 at best) than on the CPU (7.9 tok/s, one prompt). Its first token takes 181 ms instead of 710 ms.
- **The Smart model, Qwen3-4B, averages 47.9 tok/s** with a first token after 439 ms. Phi-4-mini averages 55.1 tok/s and 398 ms. For answer quality, see [EVALUATION.md](EVALUATION.md).
- **Times to first token are higher than in earlier versions of this page** (139 ms for the Fast model, 198 ms for Phi-4-mini). The unchanged v4.1.0 code gives the new numbers on the same laptop today, so the old ones could not be reproduced.
- **The first question after a start takes longer.** Kairo checks each model file against its signed SHA-256 hash before loading it, once per process. In four command-line comparisons this added 2 to 9 seconds.
- **DirectML graph capture:** `onnxruntime-genai` rejects the LongRoPE `If` nodes in `Phi-3.5-mini-instruct` (128K) and silently drops to 3.3 tok/s on the CPU. The three models used here have no `If` or `Loop` nodes.

---

## 2. Auxiliary Multimodal ONNX Models: CPU FP32 vs. CPU INT8 vs. DirectML GPU

![ONNX Execution Provider Comparison](assets/ep_latency_comparison.png)

| Model | Precision | Provider | Size (MB) | Mean (ms) | P50 (ms) | P95 (ms) | SLO Budget | Result |
|---|---|---|---:|---:|---:|---:|---:|:---:|
| `intent-router-fp32` | FP32 | `CPUExecutionProvider` | 1.26 | 0.37 | 0.37 | 0.41 | 20.0 ms | PASS |
| `intent-router-int8` | INT8 | `CPUExecutionProvider` | 0.42 | 0.77 | 0.63 | 1.31 | 12.0 ms | PASS |
| `intent-router-fp32` | FP32 | `DmlExecutionProvider` | 1.26 | 1.61 | 1.61 | 1.81 | 20.0 ms | PASS |
| `ink-gesture-fp32` | FP32 | `CPUExecutionProvider` | 0.66 | 0.08 | 0.07 | 0.19 | 10.0 ms | PASS |
| `ink-gesture-int8` | INT8 | `CPUExecutionProvider` | 0.17 | 0.21 | 0.21 | 0.22 | 6.0 ms | PASS |
| `ink-gesture-fp32` | FP32 | `DmlExecutionProvider` | 0.66 | 0.54 | 0.52 | 0.65 | 10.0 ms | PASS |
| `audio-vad-fp32` | FP32 | `CPUExecutionProvider` | 0.09 | 0.03 | 0.03 | 0.05 | 8.0 ms | PASS |
| `audio-vad-int8` | INT8 | `CPUExecutionProvider` | 0.03 | 0.07 | 0.07 | 0.08 | 5.0 ms | PASS |
| `vision-resnet18-fp32` | FP32 | `CPUExecutionProvider` | 44.58 | 12.47 | 8.77 | 29.32 | 50.0 ms | PASS |
| `vision-resnet18-int8` | INT8 | `CPUExecutionProvider` | 11.2 | 13.56 | 13.41 | 17.07 | 40.0 ms | PASS |
| `vision-resnet18-fp32` | FP32 | `DmlExecutionProvider` | 44.58 | 16.11 | 15.88 | 17.65 | 50.0 ms | PASS |

### Key Hardware Crossover Insights
1. **Small classifiers belong on the CPU.** For the intent router and ink model, CPU FP32 has a P95 3.4 to 4.4 times lower than DirectML (0.41 ms against 1.81 ms for the router), because sending work to the GPU costs more than the work itself.
2. **INT8 makes the files smaller, not always faster.** ResNet-18 shrinks from 44.58 MB to 11.20 MB. Its CPU P95 falls from 29.32 ms to 17.07 ms, but its median rises from 8.77 ms to 13.41 ms. The small INT8 models are slower than their FP32 versions here.

![Quantization Footprint](assets/quantization_footprint.png)


---

## 3. Epzero vector search

`python python/benchmark_epzero_rag.py`, Epzero 1.4.0, 384 dimensions, `k=10`, 100 queries, single queries:

| Chunks | Exact scan P95 | Epzero `recall=0.95` P95 | Speedup (mean) | Recall@10 | Build time | **Kairo setting** P95 | **Kairo setting** Recall@10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.058 ms | 0.017 ms | 1.75× | 91.1% | 0.25 s | 0.10 ms | 100.0% |
| 2,500 | 0.118 ms | 0.065 ms | 1.64× | 87.2% | 2.20 s | 0.53 ms | 100.0% |
| 10,000 | 0.437 ms | 0.259 ms | 1.42× | 93.3% | 3.18 s | 1.67 ms | 100.0% |
| 25,000 | 0.931 ms | 0.695 ms | 1.33× | 95.3% | 8.20 s | 2.94 ms | 99.0% |

- **The vectors are random**, which is the hardest case for a graph index. This measures the index, not how well Kairo finds the right document. Search quality on real documents has not been measured.
- **Kairo uses a more careful setting than the `recall=0.95` build** (`ef=2048`), so it misses almost nothing and still answers in about 3 ms at 25,000 chunks. An exact scan in NumPy is faster at these sizes (0.93 ms). Epzero is used for its crash-safe storage, keyword search and updates, not for speed at this scale.
- The times leave out computing the embedding of the question and the trip to the Python worker.

![Epzero C++20 RAG Benchmark](assets/epzero_rag_benchmark.png)

---

## 4. KV-cache across turns (`kairo bench-kv`, CPU only)

Measured with `qwen2.5-1.5b-int4-dml`. `onnxruntime-genai` 0.14.1 can keep a conversation's KV-cache on the CPU (`Generator.RewindTo()`). DirectML does not support this, so on the GPU every turn is processed again from the start.

| Scenario | Provider | Tokens processed first | TTFT | Decode speed | Cache used |
|---|---|---:|---:|---:|:---:|
| Turn 1, long context | `DmlExecutionProvider` | 903 | 359.8 ms | 91.3 tok/s | No |
| Turn 1, long context | `CPUExecutionProvider` | 903 | 10,249.6 ms | 7.6 tok/s | No |
| Turn 2 without the cache | `CPUExecutionProvider` | 317 | 3,395.8 ms | 7.8 tok/s | No |
| **Turn 2 with the cache** | `CPUExecutionProvider` | 18 | **423.7 ms** | 7.4 tok/s | **Yes** |

The cache makes the second turn's first token 8.0 times faster on the CPU. Turn 2 without the cache processes fewer tokens than turn 1 because Kairo trims older turns.
