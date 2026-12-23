"""Signs models/manifest.json (ECDSA P-256) so Kairo accepts the catalog.

Kairo checks the signature against the release key compiled into the app, or against keys the user
trusted on this PC. Only the holder of the release key can produce the former. Anyone who rebuilds
the models locally signs with their own key, stored in models/signing_private.pem, and then runs
`kairo trust-key models/manifest_pubkey.local.pem` once.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec


# Hashes of the third-party files in the official catalog. Setup downloads them from repositories
# that others control, so a changed file must stop setup rather than be signed as if it were ours.
# (The small intent, ink, audio and ResNet models are trained or exported locally and vary.)
PRETRAINED_SHA256 = {
    "onnx/clip_vit_b32_vision_int8.onnx": "b95448754a6ae56964ec80c570c80bb9863787ee85f51b664abed8c0e5f22a7a",
    "onnx/mbert_ner_uint8.onnx": "d40fa71192abfa38e5e4704fc9933334397ba5a01c74337462b35a2a234c7379",
    "onnx/multilingual_e5_small_uint8.onnx": "ee13574a23e4384619a172d4c0c8c6b825528fde30258c56130d5e3efcc9c8f1",
    "onnx/silero_vad_v5.onnx": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
    "onnx/vit_gpt2_decoder_q8.onnx": "4cd3a527b1acd9893dec2ef8f02b5e759c0365e365976a2f44313c6095a8a256",
    "onnx/vit_gpt2_encoder_q8.onnx": "6f6e2e27c11303cf533682184543333e7ecb930a734197a0272a1e408aba2766",
    "phi-4-mini-directml-int4/model.onnx": "f8ff300b85719f79f1c220c88575626c62cc772a228244a6b96031d1a8d25250",
    "phi-4-mini-directml-int4/model.onnx.data": "b32f38f9211040b01c1483759cef7a6cce28df9f83b6b8bb91a474575d559d0f",
    "qwen2.5-1.5b-directml-int4/model.onnx": "09d14950e1e362ab5b3e783f1711af9c81793acb2646f30f63effdaae77a11bc",
    "qwen2.5-1.5b-directml-int4/model.onnx.data": "6f13389c8f11c0deb0ba855aa5e6450326312576b8bf10f60913f94451f0dfa3",
    "qwen3-4b-directml-int4/model.onnx": "3de46c3771d514e0239c5b1c180fb1e378efc9e1a0b14655631514e934399b84",
    "qwen3-4b-directml-int4/model.onnx.data": "6e776fb5dd036a3ef970ff9de808fc8cb8a36015d2c92fbbcf084514d20a4da7",
    "whisper/ggml-base.bin": "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
}


def check_pretrained(manifest: dict) -> None:
    for entry in manifest["models"]:
        for name, actual in ((entry["file"], entry["sha256"]), (entry["file"] + ".data", entry.get("weights_sha256"))):
            expected = PRETRAINED_SHA256.get(name)
            if expected and actual != expected:
                raise RuntimeError(
                    f"{name} is not the file Kairo was tested with (expected SHA-256 {expected}, got {actual}). "
                    "The download is damaged or was changed upstream. Nothing was signed."
                )


def canonical_bytes(data: bytes) -> bytes:
    """Signatures cover CRLF text, so Git's line-ending conversion cannot break them."""
    return data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


def _public_pem(key: ec.EllipticCurvePublicKey) -> bytes:
    return key.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)


def sign_manifest(models_dir: Path) -> bool:
    """Sign the manifest. Returns True when it was signed with the release key."""
    manifest_bytes = (models_dir / "manifest.json").read_bytes()
    check_pretrained(json.loads(manifest_bytes))
    private_path = models_dir / "signing_private.pem"
    local_public_path = models_dir / "manifest_pubkey.local.pem"

    if private_path.exists():
        key = serialization.load_pem_private_key(private_path.read_bytes(), password=None)
    else:
        key = ec.generate_private_key(ec.SECP256R1())
        private_path.write_bytes(key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        print(f"  Created a local signing key: {private_path.name} (keep it private; it is gitignored)")
    if not isinstance(key, ec.EllipticCurvePrivateKey):
        raise TypeError(f"{private_path} is not an elliptic-curve key")

    signature = key.sign(canonical_bytes(manifest_bytes), ec.ECDSA(hashes.SHA256()))
    (models_dir / "manifest.sig").write_text(base64.b64encode(signature).decode("ascii"), encoding="ascii")

    # manifest_pubkey.pem is the release key and is never replaced here. Overwriting it used to make
    # any locally signed catalog look like an official one.
    release = serialization.load_pem_public_key((models_dir / "manifest_pubkey.pem").read_bytes())
    if _public_pem(key.public_key()) == _public_pem(release):
        local_public_path.unlink(missing_ok=True)
        print("  Signed manifest.json with the Kairo release key.")
        return True
    local_public_path.write_bytes(_public_pem(key.public_key()))
    print(f"  Signed manifest.json with your local key. Trust it once with: kairo trust-key models/{local_public_path.name}")
    return False


if __name__ == "__main__":
    sign_manifest(Path(__file__).resolve().parent.parent / "models")
