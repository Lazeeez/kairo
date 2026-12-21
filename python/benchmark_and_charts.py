"""
Kairo Hardware Benchmark & Visualization Suite.

Combines:
  1. C# ONNX Runtime DirectML (RTX 4050 GPU) + CPU FP32/INT8 + Phi-3.5-mini-instruct GenAI benchmarks
     captured from `kairo bench --out eval/results/csharp_directml_bench.json`
  2. Python ONNX Runtime CPU quantization & memory-delta validation across FP32 vs INT8 models
  3. Publication-quality dark-theme charts saved to docs/assets/ for README & BENCHMARKS.md
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import psutil

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "eval" / "results"
ASSETS_DIR = ROOT_DIR / "docs" / "assets"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def run_python_cpu_profile() -> List[Dict]:
    manifest = json.loads((MODELS_DIR / "manifest.json").read_text(encoding="utf-8"))
    proc = psutil.Process(os.getpid())
    rows: List[Dict] = []

    for m in manifest["models"]:
        fam = m["family"]
        if fam not in ("intent_router", "ink_gesture", "audio_vad", "vision_scene"):
            continue
        path = MODELS_DIR / m["file"]
        if not path.exists():
            continue

        rss_before = proc.memory_info().rss / (1024 * 1024)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(6, os.cpu_count() or 4)
        sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        rss_after = proc.memory_info().rss / (1024 * 1024)

        if fam == "intent_router":
            inp = {"input_ids": np.ones((1, 48), dtype=np.int64)}
        elif fam == "ink_gesture":
            inp = {"ink_image": np.zeros((1, 1, 64, 64), dtype=np.float32)}
        elif fam == "audio_vad":
            inp = {"mel_spectrogram": np.zeros((1, 1, 40, 48), dtype=np.float32)}
        else:
            inp = {"rgb_image": np.zeros((1, 3, 224, 224), dtype=np.float32)}

        for _ in range(5):
            sess.run(None, inp)

        latencies = []
        for _ in range(30):
            t0 = time.perf_counter()
            sess.run(None, inp)
            latencies.append((time.perf_counter() - t0) * 1000.0)

        latencies.sort()
        p50 = latencies[int(len(latencies) * 0.50)]
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
        rows.append({
            "model_id": m["id"],
            "family": fam,
            "precision": m["precision"],
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "mean_ms": round(statistics.mean(latencies), 2),
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "rss_delta_mb": round(max(0.0, rss_after - rss_before), 1),
            "slo_p95_ms": m["slo_p95_latency_ms"],
            "slo_passed": p95 <= m["slo_p95_latency_ms"],
            "metrics": m.get("metrics", {}),
        })
    return rows


def generate_charts(csharp_report: Dict, py_rows: List[Dict]) -> None:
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

    onnx_rows = csharp_report.get("onnxBenchmarks", [])
    if onnx_rows:
        # Chart 1: DirectML GPU vs CPU FP32 vs CPU INT8 P95 Latency (ms)
        families = ["intent_router", "ink_gesture", "vision_scene"]
        labels = ["Intent Router\n(Transformer)", "Ink Gesture\n(64x64 CNN)", "Vision Scene\n(ResNet-18)"]

        def find_p95(fam: str, prec: str, ep_substr: str) -> float:
            for r in onnx_rows:
                if r["Family"] == fam and r["Precision"] == prec and ep_substr.lower() in r["ExecutionProvider"].lower():
                    return float(r["P95Ms"])
            return 0.0

        cpu_fp32 = [find_p95(f, "FP32", "CPU") for f in families]
        cpu_int8 = [find_p95(f, "INT8", "CPU") for f in families]
        dml_fp32 = [find_p95(f, "FP32", "Dml") for f in families]

        x = np.arange(len(labels))
        w = 0.25
        fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
        b1 = ax.bar(x - w, cpu_fp32, w, label="CPU FP32 (ONNX)", color="#64748B")
        b2 = ax.bar(x, cpu_int8, w, label="CPU INT8 Quantized", color="#14B8A6")
        b3 = ax.bar(x + w, dml_fp32, w, label="DirectML GPU FP32 (RTX 4050)", color="#6366F1")

        ax.set_ylabel("P95 Inference Latency (ms) — lower is better")
        ax.set_title("Kairo On-Device ONNX Runtime: CPU FP32 vs CPU INT8 vs DirectML GPU", pad=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(frameon=True, facecolor="#0E1117", edgecolor="#30363D")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.annotate(f"{h:.1f}ms", xy=(bar.get_x() + bar.get_width() / 2, h),
                                xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5, color="#F3F4F6")

        fig.tight_layout()
        fig.savefig(ASSETS_DIR / "ep_latency_comparison.png")
        plt.close(fig)

    # Chart 2: Model Size Reduction (FP32 vs INT8 Quantization)
    size_fams = ["intent_router", "ink_gesture", "audio_vad", "vision_scene"]
    size_labels = ["Intent\nRouter", "Ink\nCNN", "Audio\nVAD", "ResNet-18\nVision"]
    fp32_mb = [next((r["size_mb"] for r in py_rows if r["family"] == f and r["precision"] == "FP32"), 0) for f in size_fams]
    int8_mb = [next((r["size_mb"] for r in py_rows if r["family"] == f and r["precision"] == "INT8"), 0) for f in size_fams]

    x = np.arange(len(size_labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=160)
    b1 = ax.bar(x - w / 2, fp32_mb, w, label="FP32 Model Size (MB)", color="#6366F1")
    b2 = ax.bar(x + w / 2, int8_mb, w, label="INT8 Quantized Size (MB)", color="#14B8A6")
    ax.set_ylabel("Artifact Size (MB) — lower is better")
    ax.set_title("Dynamic INT8 Quantization Footprint Reduction (4x Smaller Vision Backbone)", pad=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(size_labels)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True, facecolor="#0E1117", edgecolor="#30363D")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}MB", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5, color="#F3F4F6")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "quantization_footprint.png")
    plt.close(fig)

    # Chart 3: Dual-SLM Tiered Performance — Qwen2.5-1.5B (Fast DML) vs Phi-4-mini (Smart DML) vs CPU Baseline
    llm_runs = csharp_report.get("phi3DirectMlBenchmarks") or []
    if llm_runs:
        grouped: Dict[str, List[Dict]] = {}
        for r in llm_runs:
            key = r.get("tier") or r.get("provider", "Run")
            grouped.setdefault(key, []).append(r)

        tier_names = list(grouped.keys())
        avg_tps = [statistics.mean(float(x["tokensPerSecond"]) for x in grouped[k]) for k in tier_names]
        avg_ttft = [statistics.mean(float(x["ttftMs"]) for x in grouped[k]) for k in tier_names]
        colors = []
        for k in tier_names:
            if "CPU" in k:
                colors.append("#EF4444")
            elif "Qwen" in k:
                colors.append("#14B8A6")
            else:
                colors.append("#6366F1")

        short_labels = [k.replace(" (", "\n(") for k in tier_names]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.5), dpi=160)
        b1 = ax1.bar(short_labels, avg_tps, color=colors, width=0.52)
        ax1.set_title("Local SLM Decode Throughput (RTX 4050 DirectML vs CPU)", fontsize=9.8, fontweight="bold")
        ax1.set_ylabel("Tokens / Second (higher is better)")
        ax1.grid(axis="y", linestyle="--", alpha=0.5)
        for bar in b1:
            h = bar.get_height()
            ax1.annotate(f"{h:.1f} tok/s", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")

        b2 = ax2.bar(short_labels, avg_ttft, color=colors, width=0.52)
        ax2.set_title("Mean Time To First Token — TTFT (ms)", fontsize=9.8, fontweight="bold")
        ax2.set_ylabel("Latency (ms) — lower is better")
        ax2.grid(axis="y", linestyle="--", alpha=0.5)
        for bar in b2:
            h = bar.get_height()
            ax2.annotate(f"{h:.0f} ms", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")

        fig.tight_layout()
        fig.savefig(ASSETS_DIR / "phi3_directml_performance.png")
        plt.close(fig)


def main():
    py_rows = run_python_cpu_profile()
    (RESULTS_DIR / "python_cpu_profile.json").write_text(json.dumps(py_rows, indent=2), encoding="utf-8")

    csharp_path = RESULTS_DIR / "csharp_directml_bench.json"
    csharp_report = json.loads(csharp_path.read_text(encoding="utf-8")) if csharp_path.exists() else {}
    generate_charts(csharp_report, py_rows)
    print(f"Saved Python CPU profile ({len(py_rows)} models) and generated charts in {ASSETS_DIR}")


if __name__ == "__main__":
    main()
