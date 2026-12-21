"""
Downloads Phase B/C pretrained ONNX models, verifies runtime compatibility on x64 CPU,
adds multi-silicon target_arch metadata to models/manifest.json, and re-signs with ECDSA P-256:
  1. Xenova/bert-base-multilingual-cased-ner-hrl (model_uint8.onnx, 178 MB)
     -> Unstructured PER / ORG / LOC PII entity detection across English & Japanese
  2. Xenova/vit-gpt2-image-captioning (encoder_model_quantized.onnx + decoder_model_quantized.onnx)
     -> True generative natural-language visual captioning for non-text screenshots & photos
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
ONNX_DIR = MODELS_DIR / "onnx"
ONNX_DIR.mkdir(parents=True, exist_ok=True)

NER_BASE = "https://huggingface.co/Xenova/bert-base-multilingual-cased-ner-hrl/resolve/main"
VLM_BASE = "https://huggingface.co/Xenova/vit-gpt2-image-captioning/resolve/main"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, label: str) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {label} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        return
    print(f"  Downloading {label}...", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 180)) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    print(f"  Saved {label} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)


def sign_manifest(manifest_path: Path) -> None:
    priv_path = MODELS_DIR / "signing_private.pem"
    pub_path = MODELS_DIR / "manifest_pubkey.pem"
    sig_path = MODELS_DIR / "manifest.sig"

    if priv_path.exists():
        private_key = serialization.load_pem_private_key(priv_path.read_bytes(), password=None)
    else:
        private_key = ec.generate_private_key(ec.SECP256R1())
        priv_path.write_bytes(
            private_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )

    pub_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    pub_path.write_bytes(pub_pem)

    signature = private_key.sign(manifest_path.read_bytes(), ec.ECDSA(hashes.SHA256()))
    sig_path.write_text(base64.b64encode(signature).decode("ascii"), encoding="ascii")
    print("  Re-signed manifest.json with ECDSA P-256.", flush=True)


def main():
    ner_model = ONNX_DIR / "mbert_ner_uint8.onnx"
    ner_vocab = ONNX_DIR / "mbert_ner_vocab.txt"
    ner_cfg = ONNX_DIR / "mbert_ner_config.json"

    vlm_enc = ONNX_DIR / "vit_gpt2_encoder_q8.onnx"
    vlm_dec = ONNX_DIR / "vit_gpt2_decoder_q8.onnx"
    vlm_vocab = ONNX_DIR / "vit_gpt2_vocab.json"
    vlm_cfg = ONNX_DIR / "vit_gpt2_config.json"

    download(f"{NER_BASE}/onnx/model_uint8.onnx", ner_model, "mBERT Multilingual NER (QUInt8)")
    download(f"{NER_BASE}/vocab.txt", ner_vocab, "mBERT NER vocab.txt")
    download(f"{NER_BASE}/config.json", ner_cfg, "mBERT NER config.json")

    download(f"{VLM_BASE}/onnx/encoder_model_quantized.onnx", vlm_enc, "ViT-GPT2 Encoder (QUInt8)")
    download(f"{VLM_BASE}/onnx/decoder_model_quantized.onnx", vlm_dec, "ViT-GPT2 Decoder (QUInt8)")
    download(f"{VLM_BASE}/vocab.json", vlm_vocab, "ViT-GPT2 vocab.json")
    download(f"{VLM_BASE}/config.json", vlm_cfg, "ViT-GPT2 config.json")

    # Smoke-test exact I/O names & verify execution on x64 CPU
    s_ner = ort.InferenceSession(str(ner_model), providers=["CPUExecutionProvider"])
    print("  mBERT NER inputs:", [(i.name, i.shape, i.type) for i in s_ner.get_inputs()])
    print("  mBERT NER outputs:", [(o.name, o.shape, o.type) for o in s_ner.get_outputs()])

    s_enc = ort.InferenceSession(str(vlm_enc), providers=["CPUExecutionProvider"])
    s_dec = ort.InferenceSession(str(vlm_dec), providers=["CPUExecutionProvider"])
    print("  ViT-GPT2 Enc inputs:", [(i.name, i.shape) for i in s_enc.get_inputs()], "outputs:", [(o.name, o.shape) for o in s_enc.get_outputs()])
    print("  ViT-GPT2 Dec inputs:", [(i.name, i.shape) for i in s_dec.get_inputs()], "outputs:", [(o.name, o.shape) for o in s_dec.get_outputs()])

    # Quick forward smoke test
    enc_out = s_enc.run(None, {s_enc.get_inputs()[0].name: np.zeros((1, 3, 224, 224), dtype=np.float32)})[0]
    dec_feeds = {s_dec.get_inputs()[0].name: np.array([[50256]], dtype=np.int64), s_dec.get_inputs()[1].name: enc_out}
    dec_out = s_dec.run(None, dec_feeds)[0]
    print(f"  ViT-GPT2 smoke OK: enc={enc_out.shape}, dec={dec_out.shape}", flush=True)

    # Update manifest.json with new models + multi-silicon target_arch tags
    manifest_path = MODELS_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    new_ids = {"mbert-ner-uint8", "vit-gpt2-encoder-q8", "vit-gpt2-decoder-q8"}
    models = [m for m in manifest["models"] if m["id"] not in new_ids]

    models.extend([
        {
            "id": "mbert-ner-uint8",
            "family": "pii_ner",
            "version": "1.0.0",
            "precision": "QUInt8",
            "file": "onnx/mbert_ner_uint8.onnx",
            "sha256": sha256_file(ner_model),
            "size_bytes": ner_model.stat().st_size,
            "preferred_ep": "CPU",
            "fallback_model_id": None,
            "slo_p95_latency_ms": 80.0,
            "slo_max_ram_mb": 340.0,
            "target_arch": ["x64-cpu", "x64-openvino", "arm64-qnn"],
            "metrics": {"pretrained": True, "languages": "multilingual (EN/JA/10+)", "entities": ["PER", "ORG", "LOC"]},
        },
        {
            "id": "vit-gpt2-encoder-q8",
            "family": "vlm_encoder",
            "version": "1.0.0",
            "precision": "QUInt8",
            "file": "onnx/vit_gpt2_encoder_q8.onnx",
            "sha256": sha256_file(vlm_enc),
            "size_bytes": vlm_enc.stat().st_size,
            "preferred_ep": "CPU",
            "fallback_model_id": "clip-vit-b32-vision-int8",
            "slo_p95_latency_ms": 140.0,
            "slo_max_ram_mb": 260.0,
            "target_arch": ["x64-cpu", "x64-dml", "arm64-qnn"],
            "metrics": {"pretrained": True, "architecture": "ViT-B/16"},
        },
        {
            "id": "vit-gpt2-decoder-q8",
            "family": "vlm_decoder",
            "version": "1.0.0",
            "precision": "QUInt8",
            "file": "onnx/vit_gpt2_decoder_q8.onnx",
            "sha256": sha256_file(vlm_dec),
            "size_bytes": vlm_dec.stat().st_size,
            "preferred_ep": "CPU",
            "fallback_model_id": None,
            "slo_p95_latency_ms": 450.0,
            "slo_max_ram_mb": 380.0,
            "target_arch": ["x64-cpu", "x64-dml", "arm64-qnn"],
            "metrics": {"pretrained": True, "architecture": "GPT-2 Caption Decoder"},
        },
    ])

    for m in models:
        if "target_arch" not in m:
            m["target_arch"] = ["x64-dml", "x64-cpu"] if m.get("preferred_ep") == "DirectML" else ["x64-cpu", "x64-openvino", "arm64-qnn"]

    manifest["catalog_version"] = "2.0.0"
    manifest["models"] = models
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sign_manifest(manifest_path)
    print(f"\nManifest v2.0.0 ready ({len(models)} models) and ECDSA P-256 signed.")


if __name__ == "__main__":
    main()
