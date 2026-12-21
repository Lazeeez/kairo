"""
Benchmarks Epzero 1.4.0 C++20 (AVX2 SIMD HNSW + BM25 Hybrid) vs naive flat brute-force cosine scan
on 384-dim embeddings matching Multilingual E5-Small used in Kairo v4.0.
Generates real measured JSON results + dark-theme chart `docs/assets/epzero_rag_benchmark.png`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import epzero
import matplotlib.pyplot as plt
import numpy as np


def benchmark() -> dict:
    rng = np.random.default_rng(42)
    dim = 384
    n_queries = 100
    top_k = 10
    scales = [500, 2500, 10000, 25000]

    queries = rng.standard_normal((n_queries, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-8

    results = []
    for n in scales:
        vecs = rng.standard_normal((n, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8

        # 1. Naive Python/NumPy flat cosine scan (exact ground truth)
        flat_lat_ms = []
        gt_indices = []
        for q in queries:
            t0 = time.perf_counter()
            sims = vecs @ q
            top_idx = np.argpartition(-sims, top_k)[:top_k]
            top_idx = top_idx[np.argsort(-sims[top_idx])]
            flat_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            gt_indices.append(set(top_idx.tolist()))

        # 2. Epzero C++20 AVX2 HNSW (recall target = 0.95)
        t_build0 = time.perf_counter()
        idx = epzero.build(vecs, metric="cosine", recall=0.95)
        build_ms = (time.perf_counter() - t_build0) * 1000.0

        # Warmup
        _ = idx.search(queries[:5], k=top_k)

        epz_lat_ms = []
        recalls = []
        for qi in range(n_queries):
            q_row = queries[qi : qi + 1]
            t0 = time.perf_counter()
            labels, _ = idx.search(q_row, k=top_k)
            epz_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            got = set(labels[0].tolist())
            recalls.append(len(got & gt_indices[qi]) / top_k)

        flat_p95 = float(np.percentile(flat_lat_ms, 95))
        epz_p95 = float(np.percentile(epz_lat_ms, 95))
        flat_mean = float(np.mean(flat_lat_ms))
        epz_mean = float(np.mean(epz_lat_ms))
        recall_at_10 = float(np.mean(recalls))
        speedup = flat_mean / max(epz_mean, 1e-6)

        row = {
            "chunks": n,
            "dim": dim,
            "flat_mean_ms": round(flat_mean, 3),
            "flat_p95_ms": round(flat_p95, 3),
            "epzero_mean_ms": round(epz_mean, 3),
            "epzero_p95_ms": round(epz_p95, 3),
            "epzero_qps": round(1000.0 / max(epz_mean, 1e-6), 1),
            "epzero_build_ms": round(build_ms, 1),
            "recall_at_10": round(recall_at_10, 4),
            "speedup_x": round(speedup, 2),
        }
        results.append(row)
        print(
            f"N={n:6d} | Flat P95={flat_p95:6.3f}ms | Epzero P95={epz_p95:6.3f}ms "
            f"| Speedup={speedup:5.2f}x | Recall@10={recall_at_10*100:5.1f}% | Build={build_ms:6.1f}ms"
        )

    report = {
        "epzero_version": str(epzero.__version__),
        "simd_level": str(epzero.simd_level()),
        "machine": str(epzero.machine()),
        "dim": dim,
        "top_k": top_k,
        "results": results,
    }
    return report


def plot_chart(report: dict, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), facecolor="#0E1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161B22")
        ax.grid(alpha=0.22, linestyle="--", color="#475569")

    rows = report["results"]
    labels = [f"{r['chunks']:,}" for r in rows]
    x = np.arange(len(rows))
    w = 0.36

    flat_p95 = [r["flat_p95_ms"] for r in rows]
    epz_p95 = [r["epzero_p95_ms"] for r in rows]
    speedups = [r["speedup_x"] for r in rows]
    recalls = [r["recall_at_10"] * 100.0 for r in rows]

    b1 = ax1.bar(x - w / 2, flat_p95, w, label="Flat Brute-Force Scan (P95)", color="#64748B")
    b2 = ax1.bar(x + w / 2, epz_p95, w, label="Epzero C++20 AVX2 HNSW (P95)", color="#14B8A6")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Indexed Document Chunks (384-dim Multilingual E5-Small)")
    ax1.set_ylabel("Query Latency P95 (ms, lower is better)")
    ax1.set_title("Local RAG Vector Search Latency: Flat Scan vs Epzero C++20", fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="#0E1117", edgecolor="#334155")
    ax1.set_ylim(0, max(flat_p95) * 1.25)

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + max(flat_p95) * 0.02, f"{h:.2f}ms", ha="center", va="bottom", fontsize=8.5, color="#CBD5E1")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + max(flat_p95) * 0.02, f"{h:.2f}ms", ha="center", va="bottom", fontsize=8.5, color="#5EEAD4", fontweight="bold")

    bars_sp = ax2.bar(x, speedups, width=0.48, color="#6366F1", label="Mean Search Speedup (×)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Indexed Document Chunks (384-dim)")
    ax2.set_ylabel("Speedup vs Flat Scan (×)")
    ax2.set_title(f"Epzero {report['epzero_version']} ({report['simd_level'].upper()}) Speedup & Recall@10", fontweight="bold", pad=10)
    ax2.set_ylim(0, max(speedups) * 1.32)

    for bar, r in zip(bars_sp, recalls):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + max(speedups) * 0.03, f"{h:.1f}×\n({r:.1f}% R@10)", ha="center", va="bottom", fontsize=8.5, color="#E2E8F0", fontweight="bold")

    fig.suptitle(f"Kairo v4.0 Local RAG Storage Benchmark — {report['machine']}", fontsize=12, fontweight="bold", color="#F8FAFC", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    rep = benchmark()
    root = Path(__file__).resolve().parent.parent
    (root / "docs" / "epzero_benchmark.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    plot_chart(rep, root / "docs" / "assets" / "epzero_rag_benchmark.png")
    print("Saved docs/epzero_benchmark.json and docs/assets/epzero_rag_benchmark.png")
