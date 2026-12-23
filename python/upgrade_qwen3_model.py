"""
Downloads Qwen3-4B INT4 DirectML ONNX (`imsufan/Qwen3-4B-DML-ONNX`, zero If/Loop nodes,
3.05 GB weights, full DirectML Graph Capture support), verifies ONNX graph safety,
registers `qwen3-4b-int4-dml` in the model catalog (v4.1.0), and signs it again with ECDSA P-256.
"""
from __future__ import annotations

import time
from pathlib import Path

from install_models import fetch_pretrained, sha256_file
from manifest_signing import load_manifest, save_manifest, sign_manifest


REPO = "imsufan/Qwen3-4B-DML-ONNX"

def main() -> None:
    root = Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    target_dir = models_dir / "qwen3-4b-directml-int4"

    print(f"=== Downloading {REPO} -> {target_dir} ===")
    fetch_pretrained("qwen3-4b-directml-int4/")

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

    manifest = load_manifest(models_dir)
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
    manifest_path = save_manifest(models_dir, manifest)
    sign_manifest(models_dir)
    print(f"Registered qwen3-4b-int4-dml ({total_bytes / 1e9:.2f} GB) in {manifest_path.name} (total {len(models_list)} models).")


if __name__ == "__main__":
    main()
