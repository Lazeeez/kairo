"""
Automated Python regression & quality gate tests for Kairo ONNX models.
Verifies manifest schema, SHA-256 checksums, INT8 quantization fidelity, and CPU SLO latency budgets.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from manifest_signing import active_manifest

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
MANIFEST_PATH = active_manifest(MODELS_DIR)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def manifest():
    assert MANIFEST_PATH.exists(), f"{MANIFEST_PATH} missing — run python/setup_models.py"
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_manifest_schema_and_onnx_hashes(manifest):
    assert manifest["schema_version"] == "1.0.0"
    assert len(manifest["models"]) >= 8
    for m in manifest["models"]:
        p = MODELS_DIR / m["file"]
        assert p.exists(), f"Missing model artifact: {p}"
        # Skip hashing >100MB external LLM weights in fast unit test, verify graph & all ONNX helpers
        if p.stat().st_size < 100_000_000:
            assert sha256_file(p) == m["sha256"], f"SHA-256 mismatch for {m['id']}"


def test_int8_quantization_reduces_vision_footprint(manifest):
    fp32 = next(m for m in manifest["models"] if m["id"] == "vision-resnet18-fp32")
    int8 = next(m for m in manifest["models"] if m["id"] == "vision-resnet18-int8")
    ratio = fp32["size_bytes"] / int8["size_bytes"]
    assert ratio >= 3.0, f"Expected >=3x size reduction from FP32 to INT8, got {ratio:.2f}x"
    assert int8["metrics"]["fp32_int8_cosine_sim"] >= 0.98


def test_intent_router_accuracy_and_latency_slo(manifest):
    vocab = json.loads((MODELS_DIR / manifest["vocab_file"]).read_text(encoding="utf-8"))
    labels = json.loads((MODELS_DIR / manifest["labels_file"]).read_text(encoding="utf-8"))
    model_path = MODELS_DIR / "onnx" / "intent_router_int8.onnx"
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def run_text(text: str):
        ids = np.zeros((1, 48), dtype=np.int64)
        for i, tok in enumerate(text.lower().split()[:48]):
            ids[0, i] = vocab.get(tok, 1)
        t0 = time.perf_counter()
        li, ls, comp = sess.run(None, {"input_ids": ids})
        ms = (time.perf_counter() - t0) * 1000.0
        return labels["intents"][int(li.argmax())], labels["sensitivities"][int(ls.argmax())], float(comp[0]), ms

    # Warmup
    run_text("warmup query")

    intent, sens, _, ms = run_text("translate this japanese text into clear english")
    assert intent == "translate_en_ja"
    assert ms < 25.0, f"Intent router INT8 exceeded latency SLO: {ms:.2f}ms"

    _, sens_pii, _, _ = run_text("confidential ssn 123-45-6789 password secret credentials")
    assert sens_pii == "sensitive_pii"


def test_ink_and_audio_onnx_models_execute_within_slo():
    ink_sess = ort.InferenceSession(str(MODELS_DIR / "onnx" / "ink_gesture_int8.onnx"), providers=["CPUExecutionProvider"])
    x_ink = np.zeros((1, 1, 64, 64), dtype=np.float32)
    ink_sess.run(None, {"ink_image": x_ink})
    t0 = time.perf_counter()
    out = ink_sess.run(None, {"ink_image": x_ink})[0]
    assert out.shape == (1, 7)
    assert (time.perf_counter() - t0) * 1000.0 < 20.0

    aud_sess = ort.InferenceSession(str(MODELS_DIR / "onnx" / "audio_vad_int8.onnx"), providers=["CPUExecutionProvider"])
    x_aud = np.zeros((1, 1, 40, 48), dtype=np.float32)
    aud_sess.run(None, {"mel_spectrogram": x_aud})
    t0 = time.perf_counter()
    cls_out, vad_out = aud_sess.run(None, {"mel_spectrogram": x_aud})
    assert cls_out.shape == (1, 3)
    assert 0.0 <= float(vad_out[0]) <= 1.0
    assert (time.perf_counter() - t0) * 1000.0 < 15.0
