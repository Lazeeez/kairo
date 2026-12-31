"""
Bilingual EN/JA Workspace RAG Evaluation Harness for Kairo.

Evaluates dense (HNSW cosine) vs. hybrid (HNSW + Okapi BM25 RRF) retrieval across
12 realistic workspace files (C# code, architecture docs, Japanese meeting notes,
deployment runbook, API contract, incident postmortems) and 16 bilingual EN/JA queries.

Uses Kairo's real `models/onnx/multilingual_e5_small_uint8.onnx` + `me5_vocab.json`
when present, or falls back cleanly to a deterministic 384-dim hashed feature encoder
(reporting which encoder was used in the output JSON).

Supports both the Python `epzero` package (`epzero.Collection`) and the native C++20
shared library (`epzero_c.dll` via `ctypes`).

Outputs: `eval/results/rag_workspace_eval.json`.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DIM = 384
SEARCH_EF = 2048
CHUNK_SIZE = 650
CHUNK_OVERLAP = 100


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    source_file: str
    chunk_index: int
    text: str


def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Matches Kairo's C# LocalRagEngine.SplitIntoChunks."""
    cleaned = text.replace("\r\n", "\n").strip()
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        length = min(chunk_size, len(cleaned) - start)
        piece = cleaned[start : start + length].strip()
        if len(piece) >= 30:
            chunks.append(piece)
        if start + length >= len(cleaned):
            break
        start += max(1, chunk_size - overlap)
    return chunks


class OnnxE5Encoder:
    """Exact Python mirror of Kairo's C# OnnxEmbeddingEngine (multilingual_e5_small_uint8.onnx)."""

    def __init__(self, model_path: Path, vocab_path: Path) -> None:
        import onnxruntime as ort

        self.name = "multilingual_e5_small_uint8.onnx"
        self.dim = DIM
        self.vocab: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.bos_id = int(self.vocab.get("<s>", 0))
        self.eos_id = int(self.vocab.get("</s>", 2))
        self.unk_id = int(self.vocab.get("<unk>", 3))
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        self.session = ort.InferenceSession(
            str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def _sentencepiece_encode(self, text: str, max_len: int = 192) -> list[int]:
        ids = [self.bos_id]
        norm = "\u2581" + "\u2581".join(text.split())
        pos = 0
        n = len(norm)
        while pos < n and len(ids) < max_len - 1:
            max_span = min(16, n - pos)
            matched_id = -1
            matched_len = 1
            for span in range(max_span, 0, -1):
                piece = norm[pos : pos + span]
                tid = self.vocab.get(piece)
                if tid is not None:
                    matched_id = tid
                    matched_len = span
                    break
            ids.append(matched_id if matched_id >= 0 else self.unk_id)
            pos += matched_len
        ids.append(self.eos_id)
        return ids

    def encode(self, text: str, is_query: bool = False, max_tokens: int = 192) -> np.ndarray:
        prefixed = ("query: " if is_query else "passage: ") + text.strip()
        ids = self._sentencepiece_encode(prefixed, max_tokens)
        arr_ids = np.asarray([ids], dtype=np.int64)
        arr_mask = np.ones_like(arr_ids, dtype=np.int64)
        feeds: dict[str, np.ndarray] = {
            "input_ids": arr_ids,
            "attention_mask": arr_mask,
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(arr_ids, dtype=np.int64)

        hidden = self.session.run(None, feeds)[0][0]  # [seq_len, dim]
        pooled = hidden.mean(axis=0).astype(np.float32)
        norm = float(np.linalg.norm(pooled)) + 1e-8
        return pooled / norm


class DeterministicFeatureEncoder:
    """Zero-dependency deterministic 384-dim hashed token + character n-gram fallback encoder."""

    def __init__(self, dim: int = DIM) -> None:
        self.name = "deterministic_feature_fallback_384d"
        self.dim = dim

    def encode(self, text: str, is_query: bool = False, max_tokens: int = 192) -> np.ndarray:
        del is_query, max_tokens
        vec = np.zeros(self.dim, dtype=np.float32)
        lower = text.lower()
        tokens = re.findall(r"[a-z0-9_./:-]{2,}|[\u3040-\u30ff\u4e00-\u9fff]+", lower)
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append((f"c3:{tok[i:i+3]}", 0.75))
            elif len(tok) == 2:
                features.append((f"c2:{tok}", 1.0))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec


def load_encoder(repo_root: Path, force_fallback: bool = False) -> OnnxE5Encoder | DeterministicFeatureEncoder:
    model_path = repo_root / "models" / "onnx" / "multilingual_e5_small_uint8.onnx"
    vocab_path = repo_root / "models" / "onnx" / "me5_vocab.json"
    if not force_fallback and model_path.exists() and vocab_path.exists():
        try:
            return OnnxE5Encoder(model_path, vocab_path)
        except Exception as exc:
            print(f"[warn] Falling back from ONNX E5 encoder ({type(exc).__name__}: {exc})")
    return DeterministicFeatureEncoder(DIM)


class EpzeroPythonStore:
    def __init__(self, store_dir: str, dim: int) -> None:
        import epzero

        self._epzero = epzero
        self.backend_label = f"epzero Python ({epzero.__version__}, {epzero.simd_level()})"
        self.col = epzero.Collection.open(
            store_dir,
            dim=dim,
            metric="cosine",
            text=True,
            sync="always",
            max_elements=4096,
            M=16,
            ef_construction=200,
            lock=True,
        )

    def add_chunks(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        ids = [c.doc_id for c in chunks]
        texts = [c.text for c in chunks]
        metas = [{"source_file": c.source_file, "chunk_index": c.chunk_index} for c in chunks]
        self.col.add(ids, vectors.astype(np.float32), texts=texts, metadatas=metas)
        self.col.flush()

    def search(self, query_vec: np.ndarray, query_text: str, mode: str, top_k: int) -> list[tuple[str, float]]:
        q_arr = query_vec.astype(np.float32).reshape(1, -1)
        run = self.col.retrieve(
            ["q0"],
            vectors=q_arr if mode in ("dense", "hybrid") else None,
            texts=[query_text] if mode in ("keyword", "hybrid") else None,
            k=top_k,
            ef=SEARCH_EF,
            mode=mode,
        )
        hits: list[tuple[str, float]] = []
        for doc_id, score in run.get("q0", []):
            meta = self.col.get_metadata(doc_id) or {}
            hits.append((str(meta.get("source_file", doc_id.split("#", 1)[0])), float(score)))
        return hits

    def close(self) -> None:
        self.col.close()


class EpzeroNativeCStore:
    """Direct ctypes binding to epzero_c.dll (27-symbol stable C ABI)."""

    def __init__(self, dll_path: str, store_dir: str, dim: int) -> None:
        self._dim = dim
        self._lib = ctypes.CDLL(dll_path)

        self._lib.epzero_version.restype = ctypes.c_char_p
        self._lib.epzero_last_error.restype = ctypes.c_char_p
        self._lib.epzero_string_free.argtypes = [ctypes.c_void_p]
        self._lib.epzero_store_open.argtypes = [
            ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_size_t,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.epzero_store_open.restype = ctypes.c_void_p
        self._lib.epzero_store_upsert.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32, ctypes.c_char_p, ctypes.c_char_p,
        ]
        self._lib.epzero_store_upsert.restype = ctypes.c_int
        self._lib.epzero_store_search_dense.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
            ctypes.c_size_t, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.epzero_store_search_dense.restype = ctypes.c_int
        self._lib.epzero_store_search_hybrid.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.epzero_store_search_hybrid.restype = ctypes.c_int
        self._lib.epzero_store_get_metadata_json.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self._lib.epzero_store_get_metadata_json.restype = ctypes.c_void_p
        self._lib.epzero_store_flush.argtypes = [ctypes.c_void_p]
        self._lib.epzero_store_flush.restype = ctypes.c_int
        self._lib.epzero_store_close.argtypes = [ctypes.c_void_p]

        ver = (self._lib.epzero_version() or b"unknown").decode("utf-8", errors="replace")
        self.backend_label = f"epzero_c.dll ctypes ({ver})"

        self._handle = self._lib.epzero_store_open(
            store_dir.encode("utf-8"), dim, 2, 4096, 16, 200, 0, 1
        )
        if not self._handle:
            err = (self._lib.epzero_last_error() or b"unknown").decode("utf-8", errors="replace")
            raise RuntimeError(f"epzero_store_open failed: {err}")

    @staticmethod
    def _label_for(doc_id: str) -> int:
        return int.from_bytes(hashlib.sha256(doc_id.lower().encode("utf-8")).digest()[:8], "little")

    def add_chunks(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        for chunk, vec in zip(chunks, vectors):
            arr = np.ascontiguousarray(vec, dtype=np.float32)
            ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            meta = json.dumps({"doc_id": chunk.doc_id, "source_file": chunk.source_file, "chunk_index": chunk.chunk_index})
            rc = self._lib.epzero_store_upsert(
                self._handle,
                self._label_for(chunk.doc_id),
                ptr,
                self._dim,
                chunk.text.encode("utf-8"),
                meta.encode("utf-8"),
            )
            if rc != 0:
                err = (self._lib.epzero_last_error() or b"").decode("utf-8", errors="replace")
                raise RuntimeError(f"epzero_store_upsert failed: {err} ({rc})")
        self._lib.epzero_store_flush(self._handle)

    def search(self, query_vec: np.ndarray, query_text: str, mode: str, top_k: int) -> list[tuple[str, float]]:
        arr = np.ascontiguousarray(query_vec, dtype=np.float32)
        q_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        out_labels = (ctypes.c_uint64 * top_k)()
        out_scores = (ctypes.c_float * top_k)()
        out_count = ctypes.c_size_t(0)

        if mode == "dense":
            rc = self._lib.epzero_store_search_dense(
                self._handle, q_ptr, self._dim, top_k, SEARCH_EF,
                out_labels, out_scores, ctypes.byref(out_count),
            )
        else:
            rc = self._lib.epzero_store_search_hybrid(
                self._handle, q_ptr, self._dim, query_text.encode("utf-8"),
                top_k, SEARCH_EF, 1.0, 1.0, 60.0,
                out_labels, out_scores, ctypes.byref(out_count),
            )
        if rc != 0:
            err = (self._lib.epzero_last_error() or b"").decode("utf-8", errors="replace")
            raise RuntimeError(f"epzero native search failed: {err} ({rc})")

        hits: list[tuple[str, float]] = []
        for i in range(out_count.value):
            m_ptr = self._lib.epzero_store_get_metadata_json(self._handle, out_labels[i])
            source = ""
            if m_ptr:
                try:
                    raw = ctypes.cast(m_ptr, ctypes.c_char_p).value or b"{}"
                    meta = json.loads(raw.decode("utf-8"))
                    source = str(meta.get("source_file", ""))
                finally:
                    self._lib.epzero_string_free(m_ptr)
            hits.append((source, float(out_scores[i])))
        return hits

    def close(self) -> None:
        if self._handle:
            self._lib.epzero_store_close(self._handle)
            self._handle = None


def open_epzero_backend(store_dir: str, dim: int, backend_choice: str) -> EpzeroPythonStore | EpzeroNativeCStore:
    dll_env = os.environ.get("KAIRO_EPZERO_DLL", "").strip()
    if backend_choice == "epzero_c" or (backend_choice == "auto" and dll_env and Path(dll_env).exists()):
        dll_path = dll_env
        if not dll_path or not Path(dll_path).exists():
            raise FileNotFoundError(f"epzero_c.dll not found at KAIRO_EPZERO_DLL='{dll_path}'")
        return EpzeroNativeCStore(dll_path, store_dir, dim)

    if backend_choice in ("auto", "epzero"):
        try:
            return EpzeroPythonStore(store_dir, dim)
        except ImportError:
            if backend_choice == "epzero":
                raise

    if dll_env and Path(dll_env).exists():
        return EpzeroNativeCStore(dll_env, store_dir, dim)
    raise RuntimeError("Neither Python 'epzero' nor KAIRO_EPZERO_DLL is available.")


def evaluate_mode(
    store: EpzeroPythonStore | EpzeroNativeCStore,
    queries: list[dict[str, Any]],
    query_vectors: np.ndarray,
    mode: str,
    top_k: int = 10,
) -> dict[str, Any]:
    r1_hits = 0
    r5_hits = 0
    mrr_sum = 0.0
    latencies_ms: list[float] = []
    per_query: list[dict[str, Any]] = []
    by_lang: dict[str, list[tuple[int, int, float]]] = {}

    # Warmup pass
    _ = store.search(query_vectors[0], queries[0]["query"], mode=mode, top_k=min(top_k, 5))

    for q, qvec in zip(queries, query_vectors):
        expected = {s.lower() for s in q["expected_sources"]}
        t0 = time.perf_counter()
        raw_hits = store.search(qvec, q["query"], mode=mode, top_k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        # Deduplicate chunk hits into ordered unique source files.
        ranked_sources: list[str] = []
        seen: set[str] = set()
        for src, _ in raw_hits:
            low = src.lower()
            if low and low not in seen:
                seen.add(low)
                ranked_sources.append(src)

        rank = None
        for idx, src in enumerate(ranked_sources[:top_k], start=1):
            if src.lower() in expected:
                rank = idx
                break

        hit1 = 1 if rank == 1 else 0
        hit5 = 1 if (rank is not None and rank <= 5) else 0
        rr = (1.0 / rank) if rank is not None else 0.0

        r1_hits += hit1
        r5_hits += hit5
        mrr_sum += rr
        by_lang.setdefault(q["lang"], []).append((hit1, hit5, rr))

        per_query.append({
            "id": q["id"],
            "lang": q["lang"],
            "category": q["category"],
            "expected_sources": q["expected_sources"],
            "top5_sources": ranked_sources[:5],
            "first_relevant_rank": rank,
            "reciprocal_rank": round(rr, 4),
            "latency_ms": round(elapsed_ms, 3),
        })

    n = max(1, len(queries))
    lang_summary = {}
    for lang, rows in sorted(by_lang.items()):
        cnt = len(rows)
        lang_summary[lang] = {
            "count": cnt,
            "recall_at_1": round(sum(r[0] for r in rows) / cnt, 4),
            "recall_at_5": round(sum(r[1] for r in rows) / cnt, 4),
            "mrr_at_10": round(sum(r[2] for r in rows) / cnt, 4),
        }

    return {
        "recall_at_1": round(r1_hits / n, 4),
        "recall_at_5": round(r5_hits / n, 4),
        "mrr_at_10": round(mrr_sum / n, 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "p50_latency_ms": round(float(np.percentile(latencies_ms, 50)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "by_language": lang_summary,
        "per_query": per_query,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kairo bilingual EN/JA workspace RAG evaluation.")
    parser.add_argument("--backend", choices=["auto", "epzero", "epzero_c"], default="auto")
    parser.add_argument("--fallback-encoder", action="store_true", help="Force deterministic feature encoder.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    corpus_dir = repo_root / "eval" / "rag_workspace_corpus"
    queries_path = repo_root / "eval" / "rag_workspace_queries.json"
    out_path = repo_root / "eval" / "results" / "rag_workspace_eval.json"

    corpus_files = sorted(p for p in corpus_dir.iterdir() if p.is_file())
    if not corpus_files:
        raise FileNotFoundError(f"No corpus files found in {corpus_dir}")

    chunks: list[Chunk] = []
    for fpath in corpus_files:
        content = fpath.read_text(encoding="utf-8")
        for idx, piece in enumerate(split_into_chunks(content)):
            chunks.append(Chunk(doc_id=f"{fpath.name}#{idx}", source_file=fpath.name, chunk_index=idx, text=piece))

    query_spec = json.loads(queries_path.read_text(encoding="utf-8"))
    queries: list[dict[str, Any]] = query_spec["queries"]

    encoder = load_encoder(repo_root, force_fallback=args.fallback_encoder)
    t_enc0 = time.perf_counter()
    doc_vectors = np.stack([encoder.encode(c.text, is_query=False) for c in chunks], axis=0)
    query_vectors = np.stack([encoder.encode(q["query"], is_query=True) for q in queries], axis=0)
    encode_ms = round((time.perf_counter() - t_enc0) * 1000.0, 1)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        store = open_epzero_backend(tmp_dir, encoder.dim, args.backend)
        try:
            t_idx0 = time.perf_counter()
            store.add_chunks(chunks, doc_vectors)
            index_ms = round((time.perf_counter() - t_idx0) * 1000.0, 2)

            dense_metrics = evaluate_mode(store, queries, query_vectors, mode="dense", top_k=10)
            hybrid_metrics = evaluate_mode(store, queries, query_vectors, mode="hybrid", top_k=10)
            backend_label = store.backend_label
        finally:
            store.close()

    report = {
        "dataset": query_spec["dataset"],
        "encoder": encoder.name,
        "embedding_dim": encoder.dim,
        "vector_store_backend": backend_label,
        "corpus_files": len(corpus_files),
        "total_chunks": len(chunks),
        "query_count": len(queries),
        "encode_total_ms": encode_ms,
        "index_total_ms": index_ms,
        "dense": dense_metrics,
        "hybrid": hybrid_metrics,
        "delta_hybrid_minus_dense": {
            "recall_at_1": round(hybrid_metrics["recall_at_1"] - dense_metrics["recall_at_1"], 4),
            "recall_at_5": round(hybrid_metrics["recall_at_5"] - dense_metrics["recall_at_5"], 4),
            "mrr_at_10": round(hybrid_metrics["mrr_at_10"] - dense_metrics["mrr_at_10"], 4),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"=== Kairo Bilingual Workspace RAG Eval ({report['dataset']}) ===")
    print(f"Encoder : {report['encoder']} ({report['embedding_dim']}d) | encode={encode_ms} ms")
    print(f"Backend : {report['vector_store_backend']} | index={index_ms} ms ({len(corpus_files)} files, {len(chunks)} chunks)")
    print(
        f"Dense   : R@1={dense_metrics['recall_at_1']*100:5.1f}% | "
        f"R@5={dense_metrics['recall_at_5']*100:5.1f}% | "
        f"MRR@10={dense_metrics['mrr_at_10']:.4f} | "
        f"P95={dense_metrics['p95_latency_ms']:.3f} ms"
    )
    print(
        f"Hybrid  : R@1={hybrid_metrics['recall_at_1']*100:5.1f}% | "
        f"R@5={hybrid_metrics['recall_at_5']*100:5.1f}% | "
        f"MRR@10={hybrid_metrics['mrr_at_10']:.4f} | "
        f"P95={hybrid_metrics['p95_latency_ms']:.3f} ms"
    )
    print(f"Saved   : {out_path}")


if __name__ == "__main__":
    main()
