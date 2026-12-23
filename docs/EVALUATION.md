# Model and Router Checks

Measured on 23 December 2026 on the laptop described in [BENCHMARKS.md](BENCHMARKS.md).

**These are smoke tests, not benchmarks.** Each model answers 8 prompts once. One answer is executed against test cases. The rest are scored by keywords, length and script, or by overlap with one reference translation. Nobody rated the answers. A gap of a few points means nothing.

## Language models

`python/eval_llm_quality.py` sends the same 8 prompts to each model through `kairo.exe ask --json`. It stops if a different model answered or if the answer did not come from DirectML.

![Score and speed of the three local models](assets/quality_vs_speed_eval.png)

| Model | Size | Overall | Coding (3) | EN ↔ JA (3) | Summaries (2) | Mean speed | Mean TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Fast: Qwen2.5-1.5B INT4** | 1.34 GB | 75% | 100% | 34% | 100% | 72.5 tok/s | 671 ms |
| **Smart: Qwen3-4B INT4** | 3.05 GB | 96% | 100% | 90% | 100% | 41.6 tok/s | 987 ms |
| **Alternative: Phi-4-mini INT4** | 3.41 GB | 86% | 92% | 78% | 88% | 49.7 tok/s | 942 ms |

Every question starts a new process, so these times are slower than in the running daemon.

What the saved answers show:

- **The Fast model did not translate into Japanese.** It answered both English → Japanese prompts in English. This is why Kairo sends the `EN ↔ JA` preset and `/jp` to the Smart model. Translations you type in your own words now go there too. When VRAM is low, the GPU is hot, the PC is on battery, or the Smart model is not installed, the Fast model still answers. Kairo then shows a warning next to the answer.
- **Keyword scores can be wrong.** Phi-4-mini got 75% for a C# method that returns blank text instead of the shortened string.
- The Fast model is the right default for short summaries and small coding questions: it scored the same as Qwen3-4B there at a higher speed.

An earlier version of this page compared the Fast model with Phi-4-mini only and reported 100% "pass@1". That figure came from one Python prompt.

## Intent router

Kairo works out what a prompt asks for in three steps: the chosen preset, then words that settle it ("translate", "this screenshot"), then the five closest of 144 hand-written examples, compared with the E5 model that also searches local documents. The small trained classifier (0.4 MB) decides intent only if E5 is missing. It still estimates sensitivity and complexity.

`kairo eval-intents` checks both on prompts written by hand, none of which are among the examples:

| Correct intent (8 classes) | Prompts | Examples and rules | Small classifier |
|---|---:|---:|---:|
| Held out: frozen before the rules and examples were written, scored once | 80 | **80%** | 28% |
| Earlier set: read while the router was designed | 40 | 83% | 35% |

One person wrote the prompts, the rules and the examples, so expect less from other people's wording. A prompt takes about 3 ms, and the first one in a process about 0.8 s, because the model has to load.

Most misses are general questions taken for something else, and summaries requested in unusual words. A wrong intent costs little. It is shown in the Inspector, and it can send a prompt to the slower Smart model, but it never changes your prompt or what may leave the PC.

The small classifier's other two outputs are still weak. On the 40 earlier prompts, all of them public:

| Check | Result |
|---|---:|
| Public prompts labelled public | 40% |
| Highest complexity score | 0.503 |
| Words it knows (298-word vocabulary) | 49% |

- Most of its errors in sensitivity keep a public prompt on the PC, which is the safe direction. `PrivacyGuard` checks for secrets separately and does not depend on this model.
- The Smart model needs a complexity of 0.62 and cloud escalation needs 0.72. None of the 40 prompts reached either. In practice the Smart model is chosen for translations, by preset, by a prompt longer than 220 characters, or by hand, and cloud escalation rarely starts.

## Run them again

```powershell
python python\eval_llm_quality.py            # about 10 minutes, needs the GPU and all three models
python python\eval_llm_quality.py --rescore  # scores the saved answers again
python python\eval_router_handwritten.py  # the small classifier alone
kairo.exe eval-intents eval\intent_prompts.json
```

Answers and scores are in [llm_quality_eval.json](../eval/results/llm_quality_eval.json).
