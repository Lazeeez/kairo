"""
Small quality and speed check of Kairo's three local language models.

Each model answers the same 8 prompts once through the compiled `kairo.exe ask --json`:
  1. C# / Python coding (3): one answer is executed against test cases, two are scored by keywords
  2. English <-> business Japanese (3): script, politeness keywords, and chrF against one reference
  3. Summaries and action items (2): scored by keywords, bullets and length

This is a smoke test, not a benchmark: 8 prompts, one run each, mostly keyword scoring, no human
judgement. A difference of a few points between models means nothing.

Saves eval/results/llm_quality_eval.json and generates docs/assets/quality_vs_speed_eval.png.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
KAIRO_CLI = ROOT_DIR / "src" / "Kairo.Cli" / "bin" / "Release" / "net8.0-windows10.0.19041.0" / "kairo.exe"
RESULTS_DIR = ROOT_DIR / "eval" / "results"
ASSETS_DIR = ROOT_DIR / "docs" / "assets"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def has_japanese(text: str) -> bool:
    return bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", text))


def score_coding_truncate(ans: str) -> float:
    s = 0.0
    if "null" in ans.lower() or "isnullorempty" in ans.lower(): s += 0.30
    if "length" in ans.lower(): s += 0.25
    if "substring" in ans.lower() or "[.." in ans: s += 0.25
    if "public" in ans or "def " in ans: s += 0.20
    return round(min(1.0, s), 3)


def score_coding_deadlock(ans: str) -> float:
    low = ans.lower()
    s = 0.0
    if any(k in low for k in ("await", "configureawait", "async")): s += 0.40
    if any(k in low for k in (".result", ".wait()", "sync", "block", "context")): s += 0.35
    if len(ans) >= 80: s += 0.25
    return round(min(1.0, s), 3)


def extract_code_block(ans: str, lang: str = "python") -> str:
    m = re.search(rf"```{lang}\s*(.*?)```", ans, re.DOTALL | re.IGNORECASE)
    if not m:
        m = re.search(r"```\s*(.*?)```", ans, re.DOTALL)
    if m:
        return m.group(1).strip()
    # No code fence: take the longest run of lines that is valid Python, starting at the first definition.
    lines = ans.splitlines()
    start = next((i for i, line in enumerate(lines) if re.match(r"(def|import|from|class) ", line)), None)
    if lang == "python" and start is not None:
        for end in range(len(lines), start, -1):
            code = "\n".join(lines[start:end])
            try:
                compile(code, "<answer>", "exec")
                return code
            except SyntaxError:
                continue
    return ans.strip()


def score_coding_python(ans: str) -> float:
    """True execution-based pass@1 test: executes generated Python code in an isolated subprocess."""
    code = extract_code_block(ans, "python")
    harness = (
        f"{code}\n\n"
        "assert dedup_preserve_order([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]\n"
        "assert dedup_preserve_order([]) == []\n"
        "assert dedup_preserve_order(['a', 'b', 'a']) == ['a', 'b']\n"
        "print('PASS_AT_1_OK')\n"
    )
    try:
        r = subprocess.run([sys.executable, "-c", harness], capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and "PASS_AT_1_OK" in r.stdout:
            return 1.0
    except Exception:
        pass
    # Partial structural fallback credit if execution failed
    low = ans.lower()
    return round(min(0.5, (0.25 if "def dedup_preserve_order" in low else 0.0) + (0.25 if "set" in low or "dict" in low else 0.0)), 3)


def chrf_score(hyp: str, ref: str, max_n: int = 4) -> float:
    """Character n-gram F-score (chrF) suitable for Japanese and English translation quality."""
    hyp = re.sub(r"\s+", "", hyp)
    ref = re.sub(r"\s+", "", ref)
    if not hyp or not ref:
        return 0.0
    f_scores = []
    for n in range(1, max_n + 1):
        h_ng = [hyp[i : i + n] for i in range(max(0, len(hyp) - n + 1))]
        r_ng = [ref[i : i + n] for i in range(max(0, len(ref) - n + 1))]
        if not h_ng or not r_ng:
            continue
        r_counts: Dict[str, int] = {}
        for g in r_ng:
            r_counts[g] = r_counts.get(g, 0) + 1
        matches = 0
        for g in h_ng:
            if r_counts.get(g, 0) > 0:
                matches += 1
                r_counts[g] -= 1
        prec = matches / len(h_ng)
        rec = matches / len(r_ng)
        if prec + rec > 0:
            f_scores.append((2 * prec * rec) / (prec + rec))
        else:
            f_scores.append(0.0)
    return round(sum(f_scores) / max(len(f_scores), 1), 3)


def score_en_to_ja_keigo(ans: str, reference: str) -> float:
    s = 0.0
    if has_japanese(ans): s += 0.35
    if any(k in ans for k in ("ありがとう", "感謝", "恐れ入り", "いただき", "お願い", "申し上げ", "ございます", "存じます")):
        s += 0.35
    ascii_ratio = sum(1 for c in ans if c.isascii() and c.isalpha()) / max(len(ans), 1)
    if ascii_ratio < 0.20: s += 0.30
    elif ascii_ratio < 0.40: s += 0.15
    ref_chrf = chrf_score(ans, reference)
    return round(min(1.0, 0.80 * s + 0.20 * min(1.0, ref_chrf * 2.0)), 3)


def score_ja_to_en(ans: str) -> float:
    low = ans.lower()
    s = 0.0
    if any(k in low for k in ("on-device", "local", "device")): s += 0.35
    if any(k in low for k in ("privacy", "private", "security")): s += 0.35
    if any(k in low for k in ("latency", "delay", "fast", "speed", "offline")): s += 0.30
    return round(min(1.0, s), 3)


def score_summary(ans: str) -> float:
    low = ans.lower()
    s = 0.0
    if any(m in ans for m in ("- ", "* ", "1.", "•")): s += 0.25
    hits = sum(1 for kw in ("directml", "vram", "cpu", "int8", "privacy", "local") if kw in low)
    s += min(0.55, hits * 0.15)
    if 60 <= len(ans) <= 950: s += 0.20
    return round(min(1.0, s), 3)


def score_actions(ans: str) -> float:
    low = ans.lower()
    s = 0.0
    if any(m in ans for m in ("- ", "* ", "1.", "[ ]")): s += 0.30
    hits = sum(1 for kw in ("kenji", "friday", "benchmark", "sara", "security", "monday") if kw in low)
    s += min(0.70, hits * 0.14)
    return round(min(1.0, s), 3)


# Tier name, CLI flag, the model that must actually answer, chart label, chart color
TIERS = [
    ("Fast", "--fast", "qwen2.5-1.5b-int4-dml", "Fast: Qwen2.5-1.5B (1.34 GB)", "#14B8A6"),
    ("Smart", "--smart", "qwen3-4b-int4-dml", "Smart: Qwen3-4B (3.05 GB)", "#6366F1"),
    ("Phi4", "--phi4", "phi-4-mini-int4-dml", "Alternative: Phi-4-mini (3.41 GB)", "#F59E0B"),
]

EVAL_TASKS: List[Dict] = [
    {
        "id": "code_csharp_truncate",
        "category": "Coding",
        "prompt": "Write a concise C# static method SafeTruncate(string? input, int maxLength) that safely handles null and short strings.",
        "scorer": score_coding_truncate,
    },
    {
        "id": "code_csharp_deadlock",
        "category": "Coding",
        "prompt": "In 3 concise sentences, explain why calling .Result on an async Task inside a WPF UI thread causes a deadlock and how to fix it.",
        "scorer": score_coding_deadlock,
    },
    {
        "id": "code_python_dedup",
        "category": "Coding",
        "prompt": "Write a concise Python function dedup_preserve_order(items) that removes duplicates while preserving order in O(n) time.",
        "scorer": score_coding_python,
    },
    {
        "id": "trans_en_ja_1",
        "category": "EN <-> JA",
        "prompt": "Translate into natural, polite business Japanese (keigo) only, with no English explanation: Thank you for reviewing the architecture proposal. Let's sync tomorrow.",
        "scorer": lambda ans: score_en_to_ja_keigo(
            ans, "アーキテクチャ提案をご確認いただきありがとうございます。明日同期いたしましょう。"),
    },
    {
        "id": "trans_en_ja_2",
        "category": "EN <-> JA",
        "prompt": "Translate into natural business Japanese (keigo) only, with no romaji or English: We completed the GPU latency benchmark and reduced memory usage by 40 percent.",
        "scorer": lambda ans: score_en_to_ja_keigo(
            ans, "GPUのレイテンシベンチマークを完了し、メモリ使用量を40パーセント削減いたしました。"),
    },
    {
        "id": "trans_ja_en_1",
        "category": "EN <-> JA",
        "prompt": "Translate into clear English only: オンデバイスAIはプライバシー保護と低遅延の両立に優れており、オフライン環境でも動作します。",
        "scorer": score_ja_to_en,
    },
    {
        "id": "sum_arch",
        "category": "Summarization",
        "prompt": "Summarize into 3 short bullets: Running AI models locally on Windows with DirectML cuts latency and protects privacy. Quantizing ResNet-18 to INT8 shrinks disk size 4x while keeping CPU fallback fast when VRAM is busy.",
        "scorer": score_summary,
    },
    {
        "id": "sum_actions",
        "category": "Summarization",
        "prompt": "Extract a markdown task checklist with owners and deadlines: Kenji will run the RTX DirectML benchmark by Friday. Sara will finish the security review by Monday.",
        "scorer": score_actions,
    },
]


def run_kairo_ask(tier_flag: str, prompt: str) -> Dict:
    proc = subprocess.run(
        [str(KAIRO_CLI), "ask", tier_flag, "--json", prompt],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=True,
    )
    # Extract the JSON object from stdout (skip any native runtime stdout chatter if present)
    text = proc.stdout
    start = text.find("{")
    return json.loads(text[start:])


def generate_quality_chart(summary: Dict) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0E1117",
        "axes.facecolor": "#161B22",
        "axes.edgecolor": "#30363D",
        "axes.labelcolor": "#E5E7EB",
        "text.color": "#F3F4F6",
        "xtick.color": "#9CA3AF",
        "ytick.color": "#9CA3AF",
        "grid.color": "#262C36",
        "font.size": 10,
    })

    categories = ["Coding", "EN <-> JA", "Summarization", "Overall"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=160)
    x = np.arange(len(categories))
    w = 0.27
    bar_groups = []
    for i, (tier, _, _, label, color) in enumerate(TIERS):
        row = summary[tier]
        scores = [row["by_category"].get(c, row["overall_quality"]) * 100 for c in categories]
        bar_groups.append(ax1.bar(x + (i - 1) * w, scores, w * 0.94, label=label, color=color))
    ax1.set_ylim(0, 142)
    ax1.set_ylabel("Automated Rubric Score (%)")
    ax1.set_title("Keyword and test-case score, 8 prompts, one run each", fontweight="bold", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories)
    ax1.set_axisbelow(True)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.legend(loc="upper center", ncol=1, facecolor="#0E1117", edgecolor="#30363D", fontsize=8.3)
    for bars in bar_groups:
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.0f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)

    for tier, _, _, label, color in TIERS:
        tps, qual = summary[tier]["mean_tok_s"], summary[tier]["overall_quality"] * 100
        ax2.scatter([tps], [qual], s=220, color=color, edgecolors="#F9FAFB", linewidths=1.5, zorder=5)
        ax2.annotate(f"{label.split(': ')[1].split(' (')[0]}\n{tps:.1f} tok/s · {qual:.0f}%", xy=(tps, qual),
                     xytext=(0, -38), textcoords="offset points",
                     ha="center", fontsize=8.8, color="#F3F4F6", fontweight="bold")
    ax2.set_xlim(20, 118)
    ax2.set_ylim(50, 108)
    ax2.set_xlabel("Mean Decode Speed (tokens/sec on RTX 4050 DirectML)")
    ax2.set_ylabel("Overall score (%)")
    ax2.set_title("Score vs. speed", fontweight="bold", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "quality_vs_speed_eval.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ci-gate", action="store_true", help="Exit non-zero if Smart quality < 0.80 or speed < 30 tok/s")
    parser.add_argument("--rescore", action="store_true", help="Score the saved answers again without running any model")
    args = parser.parse_args()

    out_path = RESULTS_DIR / "llm_quality_eval.json"
    results: Dict[str, List[Dict]] = {tier: [] for tier, *_ in TIERS}
    if args.rescore:
        results = json.loads(out_path.read_text(encoding="utf-8"))["runs"]
        scorers = {task["id"]: task["scorer"] for task in EVAL_TASKS}
        for rows in results.values():
            for row in rows:
                row["quality_score"] = scorers[row["task_id"]](row["answer"])
    for tier, flag, model_id, _, _ in [] if args.rescore else TIERS:
        print(f"\n=== Evaluating {tier} Tier ({flag}) across {len(EVAL_TASKS)} tasks ===")
        for task in EVAL_TASKS:
            resp = run_kairo_ask(flag, task["prompt"])
            ans = resp.get("Answer", "")
            metrics = resp.get("Metrics", {})
            # The router may answer with a smaller model when VRAM or battery is low. Those answers
            # must not be credited to the tier that was asked for.
            if metrics.get("ModelId") != model_id or metrics.get("ActualProvider") != "DmlExecutionProvider":
                raise SystemExit(
                    f"{tier}: expected {model_id} on DirectML, got {metrics.get('ModelId')} on "
                    f"{metrics.get('ActualProvider')}. Free some VRAM, plug in the laptop, and run again. Nothing was saved."
                )
            score = task["scorer"](ans)
            rec = {
                "task_id": task["id"],
                "category": task["category"],
                "model_id": metrics.get("ModelId"),
                "provider": metrics.get("ActualProvider"),
                "quality_score": score,
                "ttft_ms": metrics.get("TimeToFirstTokenMs", 0),
                "tok_per_sec": metrics.get("TokensPerSecond", 0),
                "total_ms": metrics.get("TotalLatencyMs", 0),
                "answer": ans,
            }
            results[tier].append(rec)
            print(f"  [{task['id']:22s}] score={score:.2f} | {rec['tok_per_sec']:5.1f} tok/s | TTFT={rec['ttft_ms']:5.0f}ms | {rec['provider']}")

    summary = {}
    for tier, _, model_id, _, _ in TIERS:
        rows = results[tier]
        cats: Dict[str, List[float]] = {}
        for r in rows:
            cats.setdefault(r["category"], []).append(r["quality_score"])
        summary[tier] = {
            "model_id": model_id,
            "overall_quality": round(statistics.mean(r["quality_score"] for r in rows), 4),
            "by_category": {k: round(statistics.mean(v), 4) for k, v in cats.items()},
            "mean_tok_s": round(statistics.mean(r["tok_per_sec"] for r in rows), 2),
            "mean_ttft_ms": round(statistics.mean(r["ttft_ms"] for r in rows), 1),
        }

    out = {"summary": summary, "runs": results}
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    generate_quality_chart(summary)
    print(f"\nEvaluation Summary:\n{json.dumps(summary, indent=2)}")
    print(f"Saved results -> {out_path} and chart -> {ASSETS_DIR / 'quality_vs_speed_eval.png'}")

    if args.ci_gate:
        if summary["Smart"]["overall_quality"] < 0.80 or summary["Smart"]["mean_tok_s"] < 30.0:
            raise SystemExit("CI REGRESSION GATE FAILED: Smart tier dropped below quality/speed threshold.")
        print("CI REGRESSION GATE PASSED.")


if __name__ == "__main__":
    main()
