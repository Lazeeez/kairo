import base64
import json
import shutil
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from manifest_signing import PRETRAINED_SHA256, active_manifest, canonical_bytes, load_manifest, save_manifest, sign_manifest

MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture
def models(tmp_path):
    shutil.copy(MODELS / "manifest_pubkey.pem", tmp_path)
    (tmp_path / "manifest.json").write_bytes(b'{\n  "models": []\n}')
    return tmp_path


def verify(models: Path, key_file: str, manifest: bytes) -> None:
    key = serialization.load_pem_public_key((models / key_file).read_bytes())
    key.verify(base64.b64decode((models / "manifest.local.sig").read_text()), canonical_bytes(manifest), ec.ECDSA(hashes.SHA256()))


def test_local_key_never_replaces_the_release_key(models):
    release = (models / "manifest_pubkey.pem").read_bytes()
    assert sign_manifest(models) is False
    assert (models / "manifest_pubkey.pem").read_bytes() == release
    text = (models / "manifest.local.json").read_bytes()
    verify(models, "manifest_pubkey.local.pem", text)
    verify(models, "manifest_pubkey.local.pem", text.replace(b"\n", b"\r\n"))
    first = (models / "manifest_pubkey.local.pem").read_bytes()
    sign_manifest(models)
    assert (models / "manifest_pubkey.local.pem").read_bytes() == first


def test_changed_upstream_file_is_not_signed(models):
    name = "onnx/silero_vad_v5.onnx"
    entry = {"file": name, "sha256": PRETRAINED_SHA256[name]}
    save_manifest(models, {"models": [entry]})
    sign_manifest(models)
    (models / "manifest.local.sig").unlink()
    entry["sha256"] = "0" * 64
    save_manifest(models, {"models": [entry]})
    with pytest.raises(RuntimeError, match="Nothing was signed"):
        sign_manifest(models)
    assert not (models / "manifest.local.sig").exists()


def test_setup_leaves_the_published_catalog_alone(models):
    (models / "manifest.sig").write_text("published")
    published = (models / "manifest.json").read_bytes()
    assert active_manifest(models).name == "manifest.json"
    save_manifest(models, {**load_manifest(models), "catalog_version": "mine"})
    sign_manifest(models)
    assert load_manifest(models)["catalog_version"] == "mine"
    assert (models / "manifest.json").read_bytes() == published
    assert (models / "manifest.sig").read_text() == "published"


def test_release_key_updates_the_published_catalog(models):
    save_manifest(models, {"models": [], "catalog_version": "mine"})
    sign_manifest(models)
    (models / "manifest_pubkey.pem").write_bytes((models / "manifest_pubkey.local.pem").read_bytes())
    assert save_manifest(models, {"models": [], "catalog_version": "official"}).name == "manifest.json"
    assert sign_manifest(models) is True
    assert load_manifest(models)["catalog_version"] == "official"
    assert (models / "manifest.sig").exists() and not (models / "manifest.local.sig").exists()
