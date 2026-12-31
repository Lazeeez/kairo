"""
Kairo <-> Epzero C++20 Persistent Local Vector Store Worker (stdio JSON-RPC).

Runs 100% locally over stdin/stdout (zero TCP ports, zero network exposure),
wrapping `epzero.Collection.open(..., text=True)` for:
  - AVX2/NEON SIMD HNSW dense vector search
  - Native BM25 full-text search & Reciprocal Rank Fusion (mode="hybrid")
  - Crash-safe CRC32C Write-Ahead Log (WAL) durable storage
  - Structured metadata filtering (`where`), facets, and HNSW graph health diagnostics

Several Kairo processes share one store (the daemon answers questions while the app or CLI
indexes files), but Epzero allows a single writer. Workers therefore take turns: whoever needs
the store creates a request file, and the current holder closes the collection as soon as it is
between requests. The store is never opened without its lock, because two unlocked writers
silently overwrite each other's log.
"""
from __future__ import annotations

from contextlib import contextmanager
import inspect
import json
import os
import queue
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import epzero

LOCK_TIMEOUT_S = float(os.environ.get("KAIRO_STORE_LOCK_TIMEOUT_S", "15"))
HANDOFF_POLL_S = 0.05
STALE_REQUEST_S = 60.0

# Search beam width. Epzero's default (64) found only 24% of the true top 10 on 25,000 random
# 384-d vectors; 2048 found 99% in about 3 ms, which is nothing next to the LLM's first token.
SEARCH_EF = 2048
SUPPORTS_RETIRE_IDS = "retire_ids" in inspect.signature(epzero.Collection.add).parameters


class StoreLockedError(RuntimeError):
    """Another process holds the store and did not release it in time."""


def _is_lock_error(exc: BaseException) -> bool:
    return isinstance(exc, RuntimeError) and "already open in another writer" in str(exc)


class EpzeroBridge:
    def __init__(self, store_dir: str, dim: int = 384, lock_timeout_s: float = LOCK_TIMEOUT_S) -> None:
        self.store_dir = Path(store_dir)
        self.dim = dim
        self.lock_timeout_s = lock_timeout_s
        self.col: epzero.Collection | None = None
        # Track doc_ids per source_file in a lightweight sidecar index for O(1) delete & SHA-256 skip
        self.manifest_path = self.store_dir / "_kairo_sources.json"
        self.pending_path = self.store_dir / "_kairo_change.json"
        self._count_cache: tuple[tuple[int, ...], int, int] | None = None
        self.sources: dict[str, dict[str, Any]] = {}
        self._dirty = False  # changes since the last checkpoint
        self._request_path = self.store_dir / f"_kairo_want.{os.getpid()}.{id(self):x}"
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def _ensure_open(self) -> epzero.Collection:
        """Open the collection under its exclusive lock, asking any other holder to let go."""
        if self.col is not None:
            return self.col
        self._count_cache = None
        deadline = time.monotonic() + self.lock_timeout_s
        try:
            while True:
                self.store_dir.mkdir(parents=True, exist_ok=True)
                try:
                    self.col = epzero.Collection.open(
                        str(self.store_dir / "collection"),
                        dim=self.dim,
                        metric="cosine",
                        text=True,
                        sync="always",
                        max_elements=65536,
                        M=16,
                        ef_construction=200,
                        lock=True,
                    )
                    break
                except RuntimeError as exc:
                    # Only a held lock is worth waiting for. Corruption, version and I/O errors
                    # must reach the caller unchanged.
                    if not _is_lock_error(exc):
                        raise
                    if time.monotonic() >= deadline:
                        raise StoreLockedError(
                            "The knowledge base is in use by another Kairo process. "
                            f"Nothing was changed (waited {self.lock_timeout_s:g} s)."
                        ) from exc
                    self._request_path.touch()
                    time.sleep(HANDOFF_POLL_S)
        finally:
            self._request_path.unlink(missing_ok=True)
        try:
            self._load_sources()
        except Exception:
            self.close()
            raise
        return self.col

    def _load_sources(self) -> None:
        if self.pending_path.exists():
            self._finish_interrupted_change()
        sources = self._read_sources_file()
        if (sources is None or sum(v["chunk_count"] for v in sources.values()) != self.col.count()
                or any(doc_id not in self.col._labels for v in sources.values() for doc_id in v["doc_ids"])):
            self.sources = self._rebuild_sources()
            self._save_sources()
        else:
            self.sources = sources

    def _finish_interrupted_change(self) -> None:
        """Older Epzero versions publish the new chunks before removing the tail."""
        pending = json.loads(self.pending_path.read_text(encoding="utf-8"))
        if not pending.get("retire_ids"):
            return
        # Only finish the removal if this exact add committed. A crash before
        # add (or failed validation) must leave the previous document intact.
        first = self.col.get_metadata(pending["first_id"]) or {}
        if not pending.get("revision") or first.get("revision") != pending["revision"]:
            return
        source = first["source_file"].casefold()
        obsolete = []
        for doc_id in pending["retire_ids"]:
            meta = self.col.get_metadata(doc_id) or {}
            if meta.get("source_file", "").casefold() == source and meta.get("revision") != pending["revision"]:
                obsolete.append(doc_id)
        if obsolete:
            self._dirty = True
            self.col.remove(obsolete)
            self.col.flush()

    def _rebuild_sources(self) -> dict[str, dict[str, Any]]:
        """Recover a lost or unreadable sidecar from the metadata stored with every chunk."""
        sources: dict[str, dict[str, Any]] = {}
        for doc_id in list(self.col._labels):
            meta = self.col.get_metadata(doc_id) or {}
            name = str(meta.get("source_file") or doc_id.rpartition("#")[0])
            entry = sources.setdefault(name, {
                "source_file": name,
                "source_path": str(meta.get("source_path", name)),
                "source_type": str(meta.get("source_type", "doc")),
                "sha256": str(meta.get("sha256", "")),  # older stores re-read the file once
                "chunk_count": 0,
                "doc_ids": [],
                "indexed_utc": str(meta.get("indexed_utc", "")),
            })
            entry["doc_ids"].append(doc_id)
            entry["chunk_count"] += 1
        return sources

    def _read_sources_file(self) -> dict[str, dict[str, Any]] | None:
        """Return None when a persisted collection needs its sidecar rebuilt."""
        if self.pending_path.exists():
            return None
        for attempt in range(5):
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    return None
                for name, entry in data.items():
                    if not isinstance(name, str) or not isinstance(entry, dict) or entry.get("source_file") != name:
                        return None
                    for field in ("source_file", "source_path", "source_type", "sha256", "indexed_utc"):
                        if field in entry and not isinstance(entry[field], str):
                            return None
                    ids = entry.get("doc_ids")
                    chunk_count = entry.get("chunk_count")
                    if (
                        not isinstance(ids, list)
                        or isinstance(chunk_count, bool)
                        or not isinstance(chunk_count, int)
                        or chunk_count != len(ids)
                    ):
                        return None
                    # A count alone cannot detect a swapped source or duplicate
                    # ID. Never use such a list to retire another file's chunks.
                    if not all(isinstance(doc_id, str) and doc_id.rpartition("#")[0] == name
                               for doc_id in ids) or len(set(ids)) != len(ids):
                        return None
                return data
            except FileNotFoundError:
                return None if (self.store_dir / "collection").exists() else {}
            except ValueError:
                return None
            except PermissionError:  # Windows: another worker is replacing the file right now
                if attempt == 4:
                    raise
                time.sleep(0.02)
        return None

    def _find_source_key(self, source_file: str) -> str | None:
        if source_file in self.sources:
            return source_file
        target = source_file.casefold()
        for key in self.sources:
            if key.casefold() == target:
                return key
        return None

    def _peek_sources(self) -> dict[str, dict[str, Any]]:
        """Current sources without taking the store away from another process."""
        if self.col is None:
            sources = self._read_sources_file()
            if sources is not None:
                return sources
            self._ensure_open()  # unreadable sidecar: rebuild it from the collection
        return self.sources

    def release_if_requested(self) -> bool:
        """Called between requests: hand the store over when another worker is waiting for it."""
        if self.col is None:
            return False
        waiting = False
        for req in self.store_dir.glob("_kairo_want.*"):
            try:
                if time.time() - req.stat().st_mtime > STALE_REQUEST_S:
                    req.unlink(missing_ok=True)  # left behind by a killed process
                else:
                    waiting = True
            except OSError:
                pass
        if waiting:
            self.close()
        return waiting

    @staticmethod
    def _write_json(path: Path, data: dict) -> None:
        tmp = path.with_suffix(".tmp")
        # The complete source list is rewritten on every edit. Compact JSON
        # avoids building indentation strings for every chunk in the store.
        tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        for attempt in range(50):
            try:
                tmp.replace(path)
                return
            except PermissionError:  # Windows: another worker is reading the file right now
                if attempt == 49:
                    raise
                time.sleep(0.02)

    def _save_sources(self) -> None:
        self._write_json(self.manifest_path, self.sources)
        self.pending_path.unlink(missing_ok=True)

    @contextmanager
    def _editing_sources(self, pending=None):
        # Publish intent under the collection lock. Any interrupted edit makes
        # the old manifest suspect, including replacements of the same size.
        self._write_json(self.pending_path, pending or {})
        self._dirty = True
        try:
            yield
            self._save_sources()
        except Exception:
            # The next request must reconcile under the lock before reading.
            self.close()
            raise

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op", "")
        if op == "count":
            return self.count()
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

    def _manifest_version(self) -> tuple[int, ...] | None:
        # Writers atomically replace the file, even when its length stays the same.
        if self.pending_path.exists():
            return None
        try:
            info = self.manifest_path.stat()
        except OSError:
            return None
        if not info.st_ino:
            return None
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def count(self) -> dict[str, Any]:
        """Keep only totals between polls by a worker that doesn't own the collection."""
        version = self._manifest_version() if self.col is None else None
        if version and self._count_cache and self._count_cache[0] == version:
            _, chunks, files = self._count_cache
            return {"ok": True, "chunk_count": chunks, "source_count": files}
        self._count_cache = None
        sources = self._peek_sources()
        chunks = sum(int(v.get("chunk_count", 0)) for v in sources.values())
        if version and self.col is None and version == self._manifest_version():
            self._count_cache = version, chunks, len(sources)
        return {"ok": True, "chunk_count": chunks, "source_count": len(sources)}

    def health(self) -> dict[str, Any]:
        self._ensure_open()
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
        self._ensure_open()
        t0 = time.perf_counter()
        source_file: str = req["source_file"]
        source_path: str = req.get("source_path", source_file)
        source_type: str = req.get("source_type", "doc")
        sha256: str = req.get("sha256", "")
        chunks: list[dict[str, Any]] = req.get("chunks", [])
        if not chunks:
            self.remove_source(source_file)
            return {"ok": True, "added": 0, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)}

        existing_key = self._find_source_key(source_file)
        old_ids = self.sources[existing_key]["doc_ids"] if existing_key is not None else []
        doc_ids = [f"{source_file}#{ch['chunk_index']}" for ch in chunks]
        leftover = sorted(set(old_ids) - set(doc_ids))
        indexed_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        pending = {}
        if leftover and not SUPPORTS_RETIRE_IDS:
            pending = {"first_id": doc_ids[0], "revision": uuid.uuid4().hex, "retire_ids": leftover}
        texts = [ch["text"] for ch in chunks]
        metadatas = [
            {
                "source_file": source_file,
                "source_path": source_path,
                "source_type": source_type,
                "chunk_index": int(ch["chunk_index"]),
                "text": ch["text"],
                "sha256": sha256,
                "indexed_utc": indexed_utc,
                **({"revision": pending["revision"]} if pending else {}),
            }
            for ch in chunks
        ]
        arr = np.asarray([ch["embedding"] for ch in chunks], dtype=np.float32)

        with self._editing_sources(pending):
            options = {"retire_ids": leftover} if SUPPORTS_RETIRE_IDS and leftover else {}
            self.col.add(doc_ids, arr, texts=texts, metadatas=metadatas, **options)
            if pending:
                self.col.remove(leftover)
            self.col.flush()
            if existing_key is not None and existing_key != source_file:
                self.sources.pop(existing_key)
            self.sources[source_file] = {
                "source_file": source_file,
                "source_path": source_path,
                "source_type": source_type,
                "sha256": sha256,
                "chunk_count": len(doc_ids),
                "doc_ids": doc_ids,
                "indexed_utc": indexed_utc,
            }
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {"ok": True, "added": len(doc_ids), "elapsed_ms": elapsed_ms}

    def search(self, req: dict[str, Any]) -> dict[str, Any]:
        self._ensure_open()
        t0 = time.perf_counter()
        live = int(self.col.count())
        if live == 0:
            return {"ok": True, "hits": [], "elapsed_ms": 0.0, "mode": req.get("mode", "hybrid")}

        mode: str = req.get("mode", "hybrid")
        top_k: int = int(req.get("top_k", 4))
        query_text: str = req.get("query_text", "")
        q_vec_list = req.get("vector")
        where = req.get("where")

        q_arr = np.asarray([q_vec_list], dtype=np.float32) if q_vec_list else None
        if q_arr is not None and (q_arr.shape != (1, self.dim) or not np.isfinite(q_arr).all()):
            raise ValueError(f"expected a query vector with {self.dim} finite values")
        q_texts = [query_text] if query_text else None

        effective_mode = mode
        if mode == "hybrid" and (q_arr is None or not q_texts):
            effective_mode = "dense" if q_arr is not None else "keyword"

        run = self.col.retrieve(
            ["q0"],
            vectors=q_arr if effective_mode in ("dense", "hybrid") else None,
            texts=q_texts if effective_mode in ("keyword", "hybrid") else None,
            k=max(1, min(top_k, live)),
            ef=SEARCH_EF,
            mode=effective_mode,
            where=where,
        )

        hits = []
        # The UI and the RAG threshold use cosine, even for a keyword or
        # fused ranking. Embeddings from external callers may not have unit norm.
        query = q_arr[0].astype(np.float64) if q_arr is not None else None
        if query is not None:
            norm = np.linalg.norm(query)
            if norm:
                query /= norm
        for doc_id, score in run.get("q0", []):
            meta = self.col.get_metadata(doc_id) or {}
            dense_sim = float(score)
            if query is not None:
                dense_sim = 0.0
                dv = self.col.get_vector(doc_id)
                if dv is not None:
                    vector = np.asarray(dv, dtype=np.float64)
                    length = np.linalg.norm(vector)
                    if length:
                        dense_sim = max(-1.0, min(1.0, float(np.dot(query, vector) / length)))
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
        self._ensure_open()
        existing_key = self._find_source_key(source_file)
        entry = self.sources.get(existing_key) if existing_key is not None else None
        removed = 0
        if entry:
            with self._editing_sources():
                removed = int(self.col.remove(entry["doc_ids"]))
                self.col.flush()
                self.sources.pop(existing_key)
        return {"ok": True, "removed": removed}

    def list_sources(self) -> dict[str, Any]:
        sources = self._peek_sources()
        items = [
            {
                "source_file": v["source_file"],
                "source_path": v.get("source_path", v["source_file"]),
                "source_type": v.get("source_type", "doc"),
                "sha256": v.get("sha256", ""),
                "chunk_count": int(v.get("chunk_count", 0)),
                "indexed_utc": v.get("indexed_utc", ""),
            }
            for v in sources.values()
        ]
        items.sort(key=lambda x: x["source_file"].lower())
        return {"ok": True, "sources": items}

    def maintain(self) -> dict[str, Any]:
        self._ensure_open()
        t0 = time.perf_counter()
        self.col.checkpoint()
        self._dirty = False
        resp: dict[str, Any] = {"ok": True}
        try:
            self.col.maintain()
        except Exception as exc:  # optional tuning; the checkpoint above already succeeded
            resp["note"] = f"{type(exc).__name__}: {exc}"
        resp["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return resp

    def clear(self) -> dict[str, Any]:
        """Remove every document while holding the lock, and rewrite the files without their text."""
        self._ensure_open()
        ids = list(self.col._labels)
        with self._editing_sources():
            if ids:
                self.col.remove(ids)
            self.sources = {}
            self.col.compact()
            self._dirty = False
        return {"ok": True, "removed": len(ids)}

    def close(self) -> None:
        col, self.col = self.col, None
        if col is None:
            return
        try:
            col.flush()
            if self._dirty:
                # The log is already durable. A checkpoint only spares the next open a full replay
                # (seconds at 25,000 chunks), so a failure here is reported but loses nothing.
                try:
                    col.checkpoint()
                    self._dirty = False
                except Exception as exc:
                    print(f"checkpoint on close failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        finally:
            col.close()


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

    # stdin is read on its own thread so the worker can also notice hand-off requests while idle.
    lines: queue.Queue[str | None] = queue.Queue()

    def read_stdin() -> None:
        for raw in sys.stdin:
            lines.put(raw)
        lines.put(None)

    threading.Thread(target=read_stdin, daemon=True).start()

    while True:
        try:
            line = lines.get(timeout=HANDOFF_POLL_S if bridge.col is not None else None)
        except queue.Empty:
            try:
                bridge.release_if_requested()
            except Exception as exc:
                print(f"store hand-off failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            continue
        if line is None:
            break
        line = line.lstrip("\ufeff").strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = bridge.handle(req)
        except StoreLockedError as exc:
            resp = {"ok": False, "code": "store_locked", "error": str(exc)}
        except Exception as exc:
            resp = {"ok": False, "code": "store_error", "error": f"{type(exc).__name__}: {exc}"}

        sys.stdout.write(json.dumps(resp, ensure_ascii=True) + "\n")
        sys.stdout.flush()
        if resp.get("shutdown"):
            break
        # A busy worker must hand over too, not only an idle one.
        try:
            bridge.release_if_requested()
        except Exception as exc:
            print(f"store hand-off failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    bridge.close()


if __name__ == "__main__":
    main()
