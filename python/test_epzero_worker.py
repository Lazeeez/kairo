"""End-to-end tests for the Epzero worker: real processes sharing one real store on disk."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("epzero")

WORKER = Path(__file__).with_name("epzero_worker.py")
DIM = 16


def test_count_reuses_totals_until_atomic_replacement(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(WORKER.parent))
    from epzero_worker import EpzeroBridge

    bridge = EpzeroBridge(str(tmp_path), DIM)
    reads = 0
    read = bridge._read_sources_file

    def counted_read():
        nonlocal reads
        reads += 1
        return read()

    monkeypatch.setattr(bridge, "_read_sources_file", counted_read)

    def publish(ids):
        entry = {"source_file": "a", "doc_ids": ids, "chunk_count": len(ids)}
        tmp = tmp_path / "new.tmp"
        tmp.write_text(json.dumps({"a": entry}).ljust(128), encoding="utf-8")
        os.utime(tmp, (1700000000, 1700000000))
        tmp.replace(bridge.manifest_path)

    publish(["a#1"])
    assert bridge.count()["chunk_count"] == 1
    assert bridge.count()["chunk_count"] == 1
    assert reads == (1 if bridge.manifest_path.stat().st_ino else 2)
    publish(["a#1", "a#2"])
    assert bridge.count()["chunk_count"] == 2
    bridge.manifest_path.unlink()
    assert bridge.count() == {"ok": True, "chunk_count": 0, "source_count": 0}
    assert bridge.col is None


class Worker:
    def __init__(self, store: Path, dim: int = DIM, **env: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, str(WORKER), str(store), str(dim)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            env={**os.environ, "PYTHONUTF8": "1", **env},
        )
        assert json.loads(self.proc.stdout.readline())["ready"]

    def call(self, op: str, **fields) -> dict:
        self.proc.stdin.write(json.dumps({"op": op, **fields}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def upsert(self, name: str, n: int, seed: int = 0, text: str = "chunk", dim: int = DIM) -> dict:
        vecs = np.random.default_rng(seed).standard_normal((n, dim))
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return self.call("upsert", source_file=name, source_path=f"C:/{name}", sha256=str(seed), chunks=[
            {"chunk_index": i, "text": f"{text} {name} {i}", "embedding": v.tolist()} for i, v in enumerate(vecs)
        ])

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.call("shutdown")
        self.proc.wait(timeout=20)
        self.proc.stdin.close()
        self.proc.stdout.close()


@pytest.fixture
def spawn(tmp_path):
    workers: list[Worker] = []

    def start(**env: str) -> Worker:
        workers.append(Worker(tmp_path / "store", **env))
        return workers[-1]

    yield start
    for w in workers:
        if w.proc.poll() is None:
            w.stop()


def test_two_processes_write_and_nothing_is_lost(spawn):
    a, b = spawn(), spawn()
    names = [[f"{who}{i}.md" for i in range(6)] for who in "AB"]

    def write(worker, files):
        return [worker.upsert(f, 20, seed=i) for i, f in enumerate(files)]

    with ThreadPoolExecutor(2) as pool:
        results = [r for part in pool.map(write, (a, b), names) for r in part]
    assert all(r["ok"] and r["added"] == 20 for r in results), results

    for w in (a, b):
        assert w.call("count")["chunk_count"] == 240
        assert w.call("health")["chunk_count"] == 240
    a.stop()
    b.stop()
    fresh = spawn()
    assert fresh.call("health")["chunk_count"] == 240
    assert [s["source_file"] for s in fresh.call("list_sources")["sources"]] == sorted(names[0] + names[1])


def test_reader_sees_documents_indexed_by_another_process(spawn):
    daemon, app = spawn(), spawn()
    assert daemon.call("health")["chunk_count"] == 0
    assert app.upsert("notes.md", 3, text="zanzibar")["ok"]
    assert daemon.call("count")["chunk_count"] == 3
    hits = daemon.call("search", query_text="zanzibar", mode="keyword", top_k=3)["hits"]
    assert {h["source_file"] for h in hits} == {"notes.md"}


def test_foreign_writer_makes_requests_fail_instead_of_opening_unlocked(spawn, tmp_path):
    import epzero

    first = spawn()
    assert first.upsert("kept.md", 5)["ok"]
    first.stop()
    # A holder that does not know the hand-off protocol, such as an older Kairo build.
    col = epzero.Collection.open(str(tmp_path / "store" / "collection"))
    try:
        w = spawn(KAIRO_STORE_LOCK_TIMEOUT_S="0.3")
        resp = w.upsert("new.md", 5)
        assert resp["ok"] is False and resp["code"] == "store_locked"
        assert w.call("count")["chunk_count"] == 5  # needs no lock
    finally:
        col.close()
    assert w.upsert("new.md", 5)["ok"]  # recovers once the holder is gone
    assert w.call("health")["chunk_count"] == 10
    assert not list((tmp_path / "store").glob("_kairo_want.*"))


def test_real_open_errors_are_reported(spawn, tmp_path):
    w = spawn()
    assert w.upsert("a.md", 5)["ok"]
    w.stop()
    (tmp_path / "store" / "collection" / "durable.json").write_text("{broken", encoding="utf-8")
    resp = spawn().call("health")
    assert resp["ok"] is False and resp["code"] == "store_error"


def test_killed_holder_loses_no_acknowledged_write(spawn):
    a = spawn()
    assert a.upsert("a.md", 30)["ok"]
    a.proc.kill()
    a.proc.wait()
    b = spawn()
    assert b.call("health")["chunk_count"] == 30


@pytest.mark.parametrize("previous_size,commit", [(2, True), (5, True), (5, False)])
def test_restart_during_source_replacement(spawn, tmp_path, previous_size, commit):
    first = spawn()
    assert first.upsert("notes.md", previous_size, seed=1, text="obsolete")["ok"]
    assert first.upsert("untouched.md", 1, seed=3, text="preserved")["ok"]
    first.stop()
    reader = spawn()
    assert reader.call("count")["chunk_count"] == previous_size + 1
    # Exit at the boundary between Epzero publication and Kairo housekeeping.
    script = """
import functools, os, sys
sys.path.insert(0, sys.argv[1])
from epzero_worker import EpzeroBridge, epzero
original = epzero.Collection.add
@functools.wraps(original)
def interrupt(*args, **kwargs):
    if sys.argv[3] == "commit":
        original(*args, **kwargs)
    os._exit(88)
epzero.Collection.add = interrupt
bridge = EpzeroBridge(sys.argv[2], 16)
bridge.upsert(dict(source_file="notes.md", source_path="C:/notes.md", sha256="new",
    chunks=[dict(chunk_index=i, text="current", embedding=[1.0]+[0.0]*15) for i in range(2)]))
"""
    result = subprocess.run([sys.executable, "-c", script, str(WORKER.parent), str(tmp_path / "store"),
                             "commit" if commit else "abort"], capture_output=True, text=True, timeout=30)
    assert result.returncode == 88, result.stderr
    size = 2 if commit else previous_size
    assert reader.call("count")["chunk_count"] == size + 1
    sources = {s["source_file"]: s for s in reader.call("list_sources")["sources"]}
    assert sources["notes.md"]["sha256"] == ("new" if commit else "1")
    assert sources["notes.md"]["chunk_count"] == size
    assert sources["untouched.md"]["sha256"] == "3"
    absent, present = ("obsolete", "current") if commit else ("current", "obsolete")
    assert reader.call("search", query_text=absent, mode="keyword", top_k=10)["hits"] == []
    assert len(reader.call("search", query_text=present, mode="keyword", top_k=10)["hits"]) == size
    assert reader.call("health")["chunk_count"] == size + 1
    assert not (tmp_path / "store" / "_kairo_change.json").exists()


def test_failed_replacement_keeps_the_previous_version(spawn):
    w = spawn()
    assert w.upsert("a.md", 5, text="original")["ok"]
    assert w.upsert("a.md", 3, dim=DIM + 1)["ok"] is False
    assert w.call("health")["chunk_count"] == 5
    assert w.upsert("a.md", 2, text="shorter")["ok"]
    assert w.call("health")["chunk_count"] == 2
    assert w.call("search", query_text="original", mode="keyword", top_k=5)["hits"] == []


def test_lost_or_corrupt_sidecar_is_rebuilt(spawn, tmp_path):
    w = spawn()
    assert w.upsert("a.md", 4)["ok"] and w.upsert("b.md", 3)["ok"]
    w.stop()
    sidecar = tmp_path / "store" / "_kairo_sources.json"
    for damage in (lambda: sidecar.write_text("", encoding="utf-8"),
                   lambda: sidecar.write_text('{"a.md": {}}', encoding="utf-8"), sidecar.unlink):
        damage()
        w = spawn()
        assert w.call("count")["chunk_count"] == 7
        assert json.loads(sidecar.read_text(encoding="utf-8"))["a.md"]["chunk_count"] == 4
        assert {s["source_file"]: s["chunk_count"] for s in w.call("list_sources")["sources"]} == {"a.md": 4, "b.md": 3}
        assert w.call("remove_source", source_file="a.md")["removed"] == 4
        assert w.upsert("a.md", 4)["ok"]
        w.stop()


@pytest.mark.parametrize("wrong", [["b.md#0", "b.md#1"], ["a.md#0", "a.md#0"], ["a.md#0", "a.md#9"]])
def test_invalid_ids_with_matching_totals_do_not_remove_other_sources(spawn, tmp_path, wrong):
    first = spawn()
    assert first.upsert("a.md", 2, text="obsolete")["ok"]
    assert first.upsert("b.md", 2, text="unrelated")["ok"]
    first.stop()
    sidecar = tmp_path / "store" / "_kairo_sources.json"
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    data["a.md"]["doc_ids"] = wrong
    sidecar.write_text(json.dumps(data), encoding="utf-8")
    reader = spawn()
    assert reader.call("remove_source", source_file="a.md")["removed"] == 2
    hits = reader.call("search", query_text="unrelated", mode="keyword", top_k=5)["hits"]
    assert [row["source_file"] for row in hits] == ["b.md", "b.md"]
    assert reader.call("health")["chunk_count"] == 2


def test_clear_erases_text_from_disk_and_other_processes(spawn, tmp_path):
    a, b = spawn(), spawn()
    assert a.upsert("secret.md", 5, text="xylophone-secret")["ok"]
    assert b.call("health")["chunk_count"] == 5
    assert a.call("clear")["ok"]
    assert b.call("health")["chunk_count"] == 0
    assert b.upsert("next.md", 2)["ok"]
    a.stop()
    b.stop()
    for f in (tmp_path / "store").rglob("*"):
        if f.is_file():
            assert b"xylophone-secret" not in f.read_bytes(), f


def test_dense_search_is_close_to_exact(spawn):
    w = spawn()
    n = 3000
    rng = np.random.default_rng(3)
    vecs = rng.standard_normal((n, DIM))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    for start in range(0, n, 500):
        assert w.call("upsert", source_file=f"f{start}", chunks=[
            {"chunk_index": i, "text": "t", "embedding": vecs[i].tolist()} for i in range(start, start + 500)
        ])["ok"]
    found = 0
    for q in rng.standard_normal((30, DIM)):
        q /= np.linalg.norm(q)
        truth = set(np.argsort(-(vecs @ q))[:10].tolist())
        found += len(truth & {h["chunk_index"] for h in w.call("search", vector=q.tolist(), mode="dense", top_k=10)["hits"]})
    assert found / 300 >= 0.99


def test_similarity_does_not_depend_on_embedding_scale(spawn):
    worker = spawn()
    assert worker.call("upsert", source_file="notes.md", chunks=[{
        "chunk_index": 0, "text": "orchard", "embedding": [3, 4] + [0] * (DIM - 2)
    }])["ok"]
    assert not worker.call("search", mode="keyword", query_text="orchard", vector=[1])["ok"]
    for mode in ("dense", "hybrid", "keyword"):
        for scale in (0.25, 10, -2):
            hits = worker.call("search", mode=mode, query_text="orchard",
                               vector=[scale] + [0] * (DIM - 1))["hits"]
            assert hits[0]["similarity"] == (0.6 if scale > 0 else -0.6)


def test_handoff_is_quick(spawn):
    a, b = spawn(), spawn()
    assert a.upsert("a.md", 20)["ok"]
    t0 = time.perf_counter()
    assert b.call("health")["chunk_count"] == 20
    assert time.perf_counter() - t0 < 5


def test_case_insensitive_upsert_and_remove_source(spawn):
    w = spawn()
    assert w.upsert("README.md", 4, text="alphaold")["ok"]
    assert w.call("health")["chunk_count"] == 4

    # Updating with different casing must replace the existing entry without leaving stale chunks or duplicates.
    assert w.upsert("readme.md", 2, text="betanew")["ok"]
    assert w.call("health")["chunk_count"] == 2
    sources = w.call("list_sources")["sources"]
    assert len(sources) == 1
    assert sources[0]["source_file"] == "readme.md"
    assert w.call("search", query_text="alphaold", mode="keyword", top_k=5)["hits"] == []

    # Removing with any casing must remove the source completely.
    assert w.call("remove_source", source_file="README.MD")["removed"] == 2
    assert w.call("health")["chunk_count"] == 0
    assert w.call("list_sources")["sources"] == []


def test_read_sources_rejects_bool_chunk_count_and_non_string_fields(spawn, tmp_path):
    w = spawn()
    assert w.upsert("a.md", 1)["ok"]
    w.stop()
    sidecar = tmp_path / "store" / "_kairo_sources.json"

    bad_payloads = [
        # bool True == 1 in Python, must be rejected and rebuilt
        {"a.md": {"source_file": "a.md", "source_path": "C:/a.md", "source_type": "doc",
                  "sha256": "0", "chunk_count": True, "doc_ids": ["a.md#0"], "indexed_utc": ""}},
        # non-string metadata fields must be rejected and rebuilt
        {"a.md": {"source_file": "a.md", "source_path": 12345, "source_type": "doc",
                  "sha256": "0", "chunk_count": 1, "doc_ids": ["a.md#0"], "indexed_utc": ""}},
        {"a.md": {"source_file": "a.md", "source_path": "C:/a.md", "source_type": "doc",
                  "sha256": None, "chunk_count": 1, "doc_ids": ["a.md#0"], "indexed_utc": ""}},
    ]

    for payload in bad_payloads:
        sidecar.write_text(json.dumps(payload), encoding="utf-8")
        w2 = spawn()
        assert w2.call("count")["chunk_count"] == 1
        rebuilt = json.loads(sidecar.read_text(encoding="utf-8"))
        assert type(rebuilt["a.md"]["chunk_count"]) is int
        assert isinstance(rebuilt["a.md"]["source_path"], str)
        assert isinstance(rebuilt["a.md"]["sha256"], str)
        w2.stop()
