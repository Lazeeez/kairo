"""
Downloads Qwen3-4B INT4 DirectML ONNX (`imsufan/Qwen3-4B-DML-ONNX`, zero If/Loop nodes,
3.05 GB weights, full DirectML Graph Capture support), verifies ONNX graph safety,
registers `qwen3-4b-int4-dml` in `models/manifest.json` (catalog v4.1.0), and re-signs
`models/manifest.sig` with ECDSA P-256.
"""
from __future__ import annotations

import base64
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

REPO = "imsufan/Qwen3-4B-DML-ONNX"
FILES = [
    "genai_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.onnx",
    "model.onnx.data",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_resumable(url: str, dest: Path, max_retries: int = 12) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    # Fetch expected total size via HEAD
    expected = None
    try:
        head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Kairo/4.1"})
        with urllib.request.urlopen(head_req, timeout=20) as r:
            cl = r.headers.get("Content-Length")
            if cl:
                expected = int(cl)
    except Exception:
        pass

    if dest.exists() and expected is not None and dest.stat().st_size == expected:
        print(f"  [skip] {dest.name} already complete ({expected / 1e6:.1f} MB)")
        return

    for attempt in range(1, max_retries + 1):
        try:
            existing = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": "Kairo/4.1"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if status == 200 and existing > 0:
                    existing = 0
                    mode = "wb"
                else:
                    mode = "ab" if existing > 0 else "wb"

                total = expected
                if total is None and resp.headers.get("Content-Length"):
                    total = existing + int(resp.headers["Content-Length"])

                t0 = time.time()
                written = existing
                last_log = 0.0
                with part.open(mode) as out:
                    while True:
                        buf = resp.read(2 * 1024 * 1024)
                        if not buf:
                            break
                        out.write(buf)
                        written += len(buf)
                        now = time.time()
                        if total and total > 10_000_000 and (now - last_log) >= 4.0:
                            pct = 100.0 * written / total
                            mb_s = (written - existing) / max(now - t0, 0.1) / 1e6
                            print(f"  [dl] {dest.name}: {written/1e6:.1f}/{total/1e6:.1f} MB ({pct:.1f}%) @ {mb_s:.1f} MB/s", flush=True)
                            last_log = now

            if expected is None or part.stat().st_size == expected:
                part.replace(dest)
                print(f"  [ok] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
                return
            raise IOError(f"Incomplete download: got {part.stat().st_size}, expected {expected}")
        except Exception as exc:
            print(f"  [retry {attempt}/{max_retries}] {dest.name}: {exc}", flush=True)
            time.sleep(min(10, attempt * 2))

    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts.")


def sign_manifest(models_dir: Path) -> None:
    manifest_path = models_dir / "manifest.json"
    priv_path = models_dir / "signing_private.pem"
    sig_path = models_dir / "manifest.sig"
    if not priv_path.exists():
        raise FileNotFoundError(f"Signing key missing: {priv_path}")
    private_key = serialization.load_pem_private_key(priv_path.read_bytes(), password=None)
    assert isinstance(private_key, ec.EllipticCurvePrivateKey)
    sig = private_key.sign(manifest_path.read_bytes(), ec.ECDSA(hashes.SHA256()))
    sig_path.write_text(base64.b64encode(sig).decode("ascii"), encoding="ascii")
    print(f"Re-signed {manifest_path.name} -> {sig_path.name} (ECDSA P-256 Base64, {len(sig)} DER bytes)")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    target_dir = models_dir / "qwen3-4b-directml-int4"
    base_url = f"https://huggingface.co/{REPO}/resolve/main"

    print(f"=== Downloading {REPO} -> {target_dir} ===")
    for fn in FILES:
        download_resumable(f"{base_url}/{fn}", target_dir / fn)

    # Verify zero control-flow nodes in model.onnx
    import onnx
    m = onnx.load(str(target_dir / "model.onnx"), load_external_data=False)
    ops = {n.op_type for n in m.graph.node}
    if any(op in ops for op in ("If", "Loop", "Scan")):
        raise RuntimeError(f"Unexpected control-flow op found in Qwen3-4B ONNX: {ops}")
    print("ONNX graph audit passed: zero If/Loop/Scan nodes (DirectML Graph Capture ready).")

    # Compute SHA-256 hashes & update manifest.json
    onnx_path = target_dir / "model.onnx"
    data_path = target_dir / "model.onnx.data"
    onnx_sha = sha256_file(onnx_path)
    data_sha = sha256_file(data_path)
    total_bytes = onnx_path.stat().st_size + data_path.stat().st_size

    manifest_path = models_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["catalog_version"] = "4.1.0"
    manifest["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    entry = {
        "id": "qwen3-4b-int4-dml",
        "family": "slm_smart",
        "version": "1.0.0",
        "precision": "INT4",
        "file": "qwen3-4b-directml-int4/model.onnx",
        "directory": "qwen3-4b-directml-int4",
        "sha256": onnx_sha,
        "weights_sha256": data_sha,
        "size_bytes": total_bytes,
        "preferred_ep": "DirectML",
        "fallback_model_id": "qwen2.5-1.5b-int4-dml",
        "slo_p95_latency_ms": 2200.0,
        "slo_max_ram_mb": 3400.0,
        "target_arch": ["X64", "Arm64"],
    }

    models_list = [x for x in manifest["models"] if x.get("id") != "qwen3-4b-int4-dml"]
    models_list.insert(0, entry)
    manifest["models"] = models_list
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sign_manifest(models_dir)
    print(f"Registered qwen3-4b-int4-dml ({total_bytes / 1e9:.2f} GB) in manifest.json (total {len(models_list)} models).")


if __name__ == "__main__":
    main()
