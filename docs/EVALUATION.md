# Automated End-to-End Quality vs. Speed Evaluation

To validate Kairo's tiered Dual-SLM routing policy empirically rather than guessing, `python/eval_llm_quality.py` invokes the compiled `kairo.exe ask --json` pipeline across **8 representative daily-driver tasks** (16 total runs) comparing **Fast Tier (`Qwen2.5-1.5B INT4`)** vs. **Smart Tier (`Phi-4-mini 3.8B INT4`)** on the RTX 4050 via `DmlExecutionProvider`.

![Quality vs Speed Pareto Evaluation](assets/quality_vs_speed_eval.png)

## Summary Results (Cold-Process End-to-End Runs via `kairo.exe`)

| Tier / Model | Disk / VRAM | Overall Quality | Coding | Summarization | EN ↔ JA | Mean Speed | Peak Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| **⚡ Fast (`Qwen2.5-1.5B INT4`)** | 1.34 GB | **83.8%** | **100%** | **100%** | 56.7% | **83.6 tok/s** | **104.5 tok/s** |
| **🧠 Smart (`Phi-4-mini 3.8B INT4`)** | 3.41 GB | **91.9%** | **100%** | **100%** | **78.3%** | **48.0 tok/s** | **54.6 tok/s** |

*(Note: Warm in-daemon TTFT is `139 ms` for Qwen2.5-1.5B and `198 ms` for Phi-4-mini; cold CLI process TTFT above includes initial DirectML shader load.)*

## Data-Driven Routing Decisions Derived From This Study
1. **Default Quick Tasks → `Qwen2.5-1.5B` (Fast):** Both models scored **100%** on concise C#/Python helper tasks, technical summarization, and action-item extraction, while `Qwen2.5-1.5B` runs **1.74× faster** (`83.6` vs. `48.0 tok/s`) at **2.5× smaller VRAM footprint** (`1.34 GB` vs. `3.41 GB`).
2. **Japanese Keigo & Complex Reasoning → `Phi-4-mini 3.8B` (Smart):** `Phi-4-mini` outperformed `Qwen2.5-1.5B` by **+21.7 percentage points** on English ↔ Business Japanese translation (`78.3%` vs. `56.7%`) thanks to its `o200k` multilingual vocabulary and 3.8B capacity. Based directly on this result, `HybridRouter`'s `Auto` tier routes both `Explain Code` and `EN ↔ JA` presets to `Phi-4-mini` whenever AC power and `>= 3.7 GB` live free DXGI VRAM are available.

## Reproducing the Evaluation
```powershell
python python\eval_llm_quality.py
```
Results are saved to [llm_quality_eval.json](file:///c:/Users/Lajat/winpr/eval/results/llm_quality_eval.json).
