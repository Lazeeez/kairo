import base64
import json
import shutil
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from manifest_signing import PRETRAINED_SHA256, canonical_bytes, sign_manifest

MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture
def models(tmp_path):
    shutil.copy(MODELS / "manifest_pubkey.pem", tmp_path)
    (tmp_path / "manifest.json").write_bytes(b'{\n  "models": []\n}')
    return tmp_path


def verify(models: Path, key_file: str, manifest: bytes) -> None:
    key = serialization.load_pem_public_key((models / key_file).read_bytes())
    key.verify(base64.b64decode((models / "manifest.sig").read_text()), canonical_bytes(manifest), ec.ECDSA(hashes.SHA256()))


def test_local_key_never_replaces_the_release_key(models):
    release = (models / "manifest_pubkey.pem").read_bytes()
    assert sign_manifest(models) is False
    assert (models / "manifest_pubkey.pem").read_bytes() == release
    text = (models / "manifest.json").read_bytes()
    verify(models, "manifest_pubkey.local.pem", text)
    verify(models, "manifest_pubkey.local.pem", text.replace(b"\n", b"\r\n"))
    first = (models / "manifest_pubkey.local.pem").read_bytes()
    sign_manifest(models)
    assert (models / "manifest_pubkey.local.pem").read_bytes() == first


def test_changed_upstream_file_is_not_signed(models):
    name = "onnx/silero_vad_v5.onnx"
    entry = {"file": name, "sha256": PRETRAINED_SHA256[name]}
    (models / "manifest.json").write_text(json.dumps({"models": [entry]}))
    sign_manifest(models)
    (models / "manifest.sig").unlink()
    entry["sha256"] = "0" * 64
    (models / "manifest.json").write_text(json.dumps({"models": [entry]}))
    with pytest.raises(RuntimeError, match="Nothing was signed"):
        sign_manifest(models)
    assert not (models / "manifest.sig").exists()
