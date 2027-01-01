"""Run with python packaging/test_mcp_restart.py <bundle>/cli/kairo.exe.

Install the local embedding model in the extracted bundle before this test.
Only synthetic documents and a new temporary Kairo profile are used.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def session_results(exe, env, calls, *, timeout=120):
    requests = [
        {"id": 1, "method": "initialize", "params": {
            "protocolVersion": "2024-11-05", "capabilities": {},
            "clientInfo": {"name": "bundle-test", "version": "1"},
        }},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
    ]
    for i, (name, args) in enumerate(calls, 3):
        requests.append({"id": i, "method": "tools/call", "params": {
            "name": "kairo_rag_" + name, "arguments": args,
        }})
    data = "".join(json.dumps({"jsonrpc": "2.0", **r}) + "\n" for r in requests)
    proc = subprocess.run([exe, "mcp"], cwd=exe.parent, env=env, input=data,
                          encoding="utf-8", stdout=subprocess.PIPE, timeout=timeout, check=True)
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [r["id"] for r in replies] == list(range(1, len(calls) + 3)), replies
    assert replies[0]["result"]["serverInfo"]["name"] == "kairo-local-rag"
    tools = {t["name"] for t in replies[1]["result"]["tools"]}
    result = []
    for (name, _), reply in zip(calls, replies[2:]):
        assert "kairo_rag_" + name in tools
        assert not reply["result"]["isError"], reply
        result.append(json.loads(reply["result"]["content"][0]["text"]))
    return result


def session(exe, env, calls):
    return dict(zip((name for name, _ in calls), session_results(exe, env, calls), strict=True))


def main(exe):
    with tempfile.TemporaryDirectory(prefix="kairo-mcp-") as tmp:
        root = Path(tmp)
        env = dict(os.environ, KAIRO_DATA_DIR=str(root / "data"),
                   KAIRO_PYTHON=str(root / "disabled.exe"))
        env.pop("KAIRO_EPZERO_DLL", None)
        doc = root / "probe.md"
        marker = "LANTERN_17829"
        doc.write_text(f"The offline retrieval probe is {marker}.", encoding="utf-8")
        for attempt in range(2):
            calls = [] if attempt else [("ingest", {"path": str(doc)})]
            calls.extend([("health", {}), ("sources", {}),
                          ("search", {"query": marker, "mode": "hybrid"})])
            results = session(exe, env, calls)
            if not attempt:
                assert results["ingest"]["chunksAdded"] > 0, results
                doc.unlink()  # Restart must read the persisted library.
            health = results["health"]
            assert health["backend"].startswith("Epzero Native"), health
            assert health["storageProtection"] not in ("", "Unavailable"), health
            assert len(results["sources"]["sources"]) == 1, results
            hits = results["search"]["hits"]
            assert hits and hits[0]["sourceFile"] == doc.name and marker in hits[0]["excerpt"], hits
            print(f'MCP start {attempt + 1} passed with {health["storageProtection"]}')

        docs = root / "workspace notes"
        docs.mkdir()
        for index in range(41):
            (docs / f"note-{index:02d}.md").write_text(
                f"Local batch verification record number {index}.", encoding="utf-8")
        first = session(exe, env, [("ingest", {"path": str(docs)})])["ingest"]
        assert first["filesAdded"] == 40 and first["nextOffset"] == 40, first
        command = [exe, "rag-ingest", "--offset", str(first["nextOffset"]), docs]
        subprocess.run(command, cwd=exe.parent, env=env, check=True, timeout=120)
        retry = session(exe, env, [("ingest", {"path": str(docs), "offset": 40}), ("sources", {})])
        assert retry["ingest"]["filesSkippedUnchanged"] == 1, retry["ingest"]
        assert retry["ingest"]["nextOffset"] is None, retry["ingest"]
        assert len(retry["sources"]["sources"]) == 42
        print("MCP to CLI continuation and final-page retry passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))
