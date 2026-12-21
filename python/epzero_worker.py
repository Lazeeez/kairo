"""
Kairo <-> Epzero C++20 Persistent Local Vector Store Worker (stdio JSON-RPC).

Runs 100% locally over stdin/stdout (zero TCP ports, zero network exposure),
wrapping `epzero.Collection.open(..., text=True)` for:
  - AVX2/NEON SIMD HNSW dense vector search
  - Native BM25 full-text search & Reciprocal Rank Fusion (mode="hybrid")
  - Crash-safe CRC32C Write-Ahead Log (WAL) durable storage
  - Structured metadata filtering (`where`), facets, and HNSW graph health diagnostics
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import epzero


class EpzeroBridge:
    def __init__(self, store_dir: str, dim: int = 384) -> None:
        self.store_dir = Path(store_dir)
        self.dim = dim
        self.col: epzero.Collection | None = None
        # Track doc_ids per source_file in a lightweight sidecar index for O(1) delete & SHA-256 skip
        self.manifest_path = self.store_dir / "_kairo_sources.json"
        self.sources: dict[str, dict[str, Any]] = {}
        self._open()

    def _open(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        col_dir = str(self.store_dir / "collection")
        try:
            self.col = epzero.Collection.open(
                col_dir,
                dim=self.dim,
                metric="cosine",
                text=True,
                sync="always",
                max_elements=65536,
                M=16,
                ef_construction=200,
                lock=True,
            )
        except Exception:
            # Allow concurrent read/CLI access cleanly when Kairo.Daemon holds the primary lock
            self.col = epzero.Collection.open(
                col_dir,
                dim=self.dim,
                metric="cosine",
                text=True,
                sync="always",
                max_elements=65536,
                M=16,
                ef_construction=200,
                lock=False,
            )
        if self.manifest_path.exists():
            try:
                self.sources = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except Exception:
                self.sources = {}

    def _save_sources(self) -> None:
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.sources, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op", "")
        if op == "health":
            return self.health()
        if op == "upsert":
            return self.upsert(req)
        if op == "search":
            return self.search(req)
        if op == "remove_source":
            return self.remove_source(req.get("source_file", ""))
        if op == "list_sources":
            return self.list_sources()
        if op == "maintain":
            return self.maintain()
        if op == "clear":
            return self.clear()
        if op == "shutdown":
            self.close()
            return {"ok": True, "shutdown": True}
        return {"ok": False, "error": f"Unknown op: {op}"}

    def health(self) -> dict[str, Any]:
        assert self.col is not None
        live_count = int(self.col.count())
        h: dict[str, Any] = {}
        if live_count > 0:
            try:
                h = self.col.health()
                if live_count < 32:
                    h["advice"] = [f"Exact-grade HNSW active ({live_count} chunks; auto-calibrates at >=32 chunks)"]
            except Exception as exc:
                h = {"note": str(exc)}
        return {
            "ok": True,
            "backend": "Epzero C++20 (HNSW + BM25 + CRC32C WAL)",
            "version": str(getattr(epzero, "__version__", "1.4.0")),
            "simd_level": str(epzero.simd_level()),
            "machine": str(epzero.machine()),
            "is_durable": bool(self.col.is_durable),
            "chunk_count": live_count,
            "source_count": len(self.sources),
            "hnsw_health": h,
        }

    def upsert(self, req: dict[str, Any]) -> dict[str, Any]:
        assert self.col is not None
        t0 = time.perf_counter()
        source_file: str = req["source_file"]
        source_path: str = req.get("source_path", source_file)
        source_type: str = req.get("source_type", "doc")
        sha256: str = req.get("sha256", "")
        chunks: list[dict[str, Any]] = req.get("chunks", [])

        # Remove previous chunks for this source_file cleanly
        old = self.sources.get(source_file)
        if old and old.get("doc_ids"):
            try:
                self.col.remove(old["doc_ids"])
            except Exception:
                pass

        if not chunks:
            self.sources.pop(source_file, None)
            self._save_sources()
            return {"ok": True, "added": 0, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)}

        doc_ids: list[str] = []
        vectors: list[list[float]] = []
        texts: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for ch in chunks:
            cid = f"{source_file}#{ch['chunk_index']}"
            doc_ids.append(cid)
            vectors.append(ch["embedding"])
            texts.append(ch["text"])
            metadatas.append(
                {
                    "source_file": source_file,
                    "source_path": source_path,
                    "source_type": source_type,
                    "chunk_index": int(ch["chunk_index"]),
                    "text": ch["text"],
                }
            )

        arr = np.asarray(vectors, dtype=np.float32)
        self.col.add(doc_ids, arr, texts=texts, metadatas=metadatas)
        self.col.flush()

        self.sources[source_file] = {
            "source_file": source_file,
            "source_path": source_path,
            "source_type": source_type,
            "sha256": sha256,
            "chunk_count": len(doc_ids),
            "doc_ids": doc_ids,
            "indexed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self._save_sources()
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {"ok": True, "added": len(doc_ids), "elapsed_ms": elapsed_ms}

    def search(self, req: dict[str, Any]) -> dict[str, Any]:
        assert self.col is not None
        t0 = time.perf_counter()
        if int(self.col.count()) == 0:
            return {"ok": True, "hits": [], "elapsed_ms": 0.0, "mode": req.get("mode", "hybrid")}

        mode: str = req.get("mode", "hybrid")
        top_k: int = int(req.get("top_k", 4))
        query_text: str = req.get("query_text", "")
        q_vec_list = req.get("vector")
        where = req.get("where")

        q_arr = np.asarray([q_vec_list], dtype=np.float32) if q_vec_list else None
        q_texts = [query_text] if query_text else None

        effective_mode = mode
        if mode == "hybrid" and (q_arr is None or not q_texts):
            effective_mode = "dense" if q_arr is not None else "keyword"

        run = self.col.retrieve(
            ["q0"],
            vectors=q_arr if effective_mode in ("dense", "hybrid") else None,
            texts=q_texts if effective_mode in ("keyword", "hybrid") else None,
            k=max(1, min(top_k, int(self.col.count()))),
            mode=effective_mode,
            where=where,
        )

        hits = []
        q_norm = q_arr[0] if q_arr is not None else None
        for doc_id, score in run.get("q0", []):
            meta = self.col.get_metadata(doc_id) or {}
            # Compute exact dense cosine similarity alongside RRF score for transparent UI display
            dense_sim = float(score)
            if q_norm is not None:
                try:
                    dv = self.col.get_vector(doc_id)
                    if dv is not None:
                        dense_sim = float(np.dot(q_norm, np.asarray(dv, dtype=np.float32)))
                except Exception:
                    pass
            hits.append(
                {
                    "doc_id": doc_id,
                    "source_file": str(meta.get("source_file", doc_id)),
                    "source_type": str(meta.get("source_type", "doc")),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "text": str(meta.get("text", "")),
                    "score": round(float(score), 5),
                    "similarity": round(dense_sim, 4),
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {"ok": True, "hits": hits, "elapsed_ms": elapsed_ms, "mode": effective_mode}

    def remove_source(self, source_file: str) -> dict[str, Any]:
        assert self.col is not None
        entry = self.sources.pop(source_file, None)
        removed = 0
        if entry and entry.get("doc_ids"):
            removed = int(self.col.remove(entry["doc_ids"]))
            self.col.flush()
        self._save_sources()
        return {"ok": True, "removed": removed}

    def list_sources(self) -> dict[str, Any]:
        items = [
            {
                "source_file": v["source_file"],
                "source_path": v.get("source_path", v["source_file"]),
                "source_type": v.get("source_type", "doc"),
                "sha256": v.get("sha256", ""),
                "chunk_count": int(v.get("chunk_count", 0)),
                "indexed_utc": v.get("indexed_utc", ""),
            }
            for v in self.sources.values()
        ]
        items.sort(key=lambda x: x["source_file"].lower())
        return {"ok": True, "sources": items}

    def maintain(self) -> dict[str, Any]:
        assert self.col is not None
        t0 = time.perf_counter()
        self.col.checkpoint()
        try:
            self.col.maintain()
        except Exception:
            pass
        return {"ok": True, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)}

    def clear(self) -> dict[str, Any]:
        self.close()
        shutil.rmtree(self.store_dir, ignore_errors=True)
        self.sources = {}
        self._open()
        return {"ok": True}

    def close(self) -> None:
        if self.col is not None:
            try:
                self.col.flush()
                self.col.close()
            except Exception:
                pass
            self.col = None


def main() -> None:
    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    store_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.getcwd(), ".epzero_store")
    dim = int(sys.argv[2]) if len(sys.argv) > 2 else 384
    bridge = EpzeroBridge(store_dir, dim=dim)

    # Signal ready on stdout
    sys.stdout.write(json.dumps({"ready": True, "version": str(epzero.__version__), "simd": str(epzero.simd_level())}, ensure_ascii=True) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.lstrip("\ufeff").strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = bridge.handle(req)
        except Exception as exc:
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        sys.stdout.write(json.dumps(resp, ensure_ascii=True) + "\n")
        sys.stdout.flush()
        if resp.get("shutdown"):
            break

    bridge.close()


if __name__ == "__main__":
    main()
