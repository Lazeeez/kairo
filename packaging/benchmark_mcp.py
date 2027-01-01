"""Evaluate an extracted Kairo bundle with local model weights and optional extra documents."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import tempfile

from test_mcp_restart import session_results

DATA = Path(__file__).resolve().parents[1] / "eval"
EXTRA = [
    ("ja", "アプリと推論ホストの間の通信方式とメモリ不足時に解放されるモデルは？", "architecture_overview.md"),
    ("ja", "残りのメモリが1.8 GBを切った場合の監視機能", "architecture_overview.md"),
    ("ja", "推論の応答ストリームの最後にどんな情報が入るか", "api_contract_v4.yaml"),
    ("ja", "モデル配布カタログの署名と更新取り消し手順", "deployment_runbook.md"),
    ("ja", "バッテリー切れで休止状態になった後の検索索引の復旧記録", "incident_2026_10_wal_recovery.md"),
    ("ja", "録音が無音になった会議の原因と対策", "incident_2026_09_wasapi_clipping.md"),
    ("ja", "量子化した埋め込みモデルを作る手順", "onnx_quantization_guide.md"),
    ("ja", "GPUメモリの空き容量と常駐モデルの計算ロジック", "VramBudgetRouter.cs"),
    ("en", "Which security meeting discussed hiding personal identifiers in clipboard data?", "meeting_tokyo_2026_10_privacy.md"),
    ("en", "What happens to an unreadable encrypted fallback file copied from a different account?", "meeting_tokyo_2026_10_privacy.md"),
    ("en", "Who reviewed the Japanese translation quality in November?", "meeting_tokyo_2026_11_localization.md"),
    ("en", "How does the translation review handle character budgets for CJK text?", "meeting_tokyo_2026_11_localization.md"),
    ("en", "Which document describes compliance with Japanese personal information law?", "privacy_compliance_jp.md"),
    ("en", "Which header is mandatory when requesting a stream of inference tokens?", "api_contract_v4.yaml"),
    ("en", "How did the laptop recover from hibernation halfway through indexing thousands of chunks?", "incident_2026_10_wal_recovery.md"),
    ("en", "What index runs when neither the shared library nor the worker can start?", "architecture_overview.md"),
]


def evaluate(exe, extra_docs):
    queries = json.loads((DATA / "rag_workspace_queries.json").read_text(encoding="utf-8"))["queries"]
    for i, (lang, query, source) in enumerate(EXTRA):
        queries.append(dict(id=f"extra_{i+1:02}", lang=lang, query=query, expected_sources=[source]))
    with tempfile.TemporaryDirectory(prefix="kairo-bilingual-") as temp:
        root = Path(temp)
        docs = root / "documents"
        shutil.copytree(DATA / "rag_workspace_corpus", docs)
        for folder in extra_docs:
            for path in sorted(folder.rglob("*.md")):
                if not path.is_symlink() and 0 < path.stat().st_size <= 32768:
                    data = path.read_bytes()
                    (docs / (hashlib.sha256(data).hexdigest() + ".md")).write_bytes(data)
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(docs.iterdir())}
        env = dict(os.environ, KAIRO_DATA_DIR=str(root / "data"), KAIRO_PYTHON=str(root / "disabled.exe"))
        env.pop("KAIRO_EPZERO_DLL", None)
        pages = []
        offset = 0
        while offset is not None:
            page, = session_results(exe, env, [("ingest", {"path": str(docs), "offset": offset})], timeout=1200)
            pages.append(page)
            following = page["nextOffset"]
            if following is not None and not offset < following < len(hashes):
                raise RuntimeError(f"Unexpected continuation {following} after {offset}")
            offset = following
        added = sum(p["filesAdded"] for p in pages)
        if added != len(hashes):
            raise RuntimeError(f"Expected {len(hashes)} indexed files, got {added}")
        result = dict(files=added, pages=len(pages), chunks=sum(p["chunksAdded"] for p in pages), corpus_sha256=hashlib.sha256(
            json.dumps(hashes, sort_keys=True).encode()).hexdigest(), queries=len(queries), modes={})
        for mode in ("dense", "hybrid"):
            calls = [("search", dict(query=q["query"], top_k=5, mode=mode)) for q in queries]
            health, *answers = session_results(exe, env, [("health", {}), *calls], timeout=600)
            if not health["backend"].startswith("Epzero Native"):
                raise RuntimeError(health)
            result["backend"] = health["backend"]
            rows = []
            for q, answer in zip(queries, answers, strict=True):
                if answer["query"] != q["query"] or answer["mode"] != mode:
                    raise RuntimeError("MCP request did not round trip")
                rank = next((i for i, h in enumerate(answer["hits"], 1)
                             if h["sourceFile"] in q["expected_sources"]), None)
                rows.append(dict(id=q["id"], lang=q["lang"], rank=rank, search_ms=answer["searchMs"]))
            summary = {}
            for lang in ("en", "ja", "all"):
                subset = [r for r in rows if lang == "all" or r["lang"] == lang]
                summary[lang] = dict(n=len(subset), first=sum(r["rank"] == 1 for r in subset),
                                     top5=sum(r["rank"] is not None for r in subset),
                                     median_ms=statistics.median(r["search_ms"] for r in subset))
            result["modes"][mode] = dict(summary=summary, rows=rows)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--extra-docs", action="append", type=Path, default=[])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.exe.resolve(strict=True), args.extra_docs), indent=2))
