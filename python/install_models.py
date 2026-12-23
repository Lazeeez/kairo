"""Downloads every model in the published catalog and checks it. Nothing is trained or signed here.

Setup runs this. The four small helper models (eight files) come from Kairo's own GitHub release and
the rest from the projects that publish them, at fixed revisions. A file is kept only if its SHA-256
is the one in models/manifest.json, so the signature on that catalog covers what is installed.

A PC that trained its own helper models (see setup_models.py) has models/manifest.local.json. Its
helper models are then left alone.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

from manifest_signing import LOCAL, PRETRAINED_SHA256, PUBLISHED, load_manifest

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

# The release that holds the helper models. It changes only when those models change.
HELPERS_URL = os.environ.get("KAIRO_HELPERS_URL", "https://github.com/Lazeeez/kairo/releases/download/v4.1.1")
HELPERS = [f"onnx/{name}_{precision}.onnx"
           for name in ("intent_router", "ink_gesture", "audio_vad", "vision_resnet18")
           for precision in ("fp32", "int8")]

_HF = "https://huggingface.co"
QWEN2 = f"{_HF}/keystone-systems/Qwen2.5-1.5B-Instruct-onnx-dml-int4/resolve/f931fb97de0e3330582d332831f8ea3c65d00595"
QWEN3 = f"{_HF}/imsufan/Qwen3-4B-DML-ONNX/resolve/928a823973401af8c9fc938233b5bab113035e05"
PHI4 = f"{_HF}/microsoft/Phi-4-mini-instruct-onnx/resolve/fc04c8f93df696602fd9f300a30d1bf2e3081347/gpu/gpu-int4-rtn-block-32"
WHISPER = f"{_HF}/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1"
CLIP = f"{_HF}/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523"
NER = f"{_HF}/Xenova/bert-base-multilingual-cased-ner-hrl/resolve/263e82c06569c8c2ac46238a7ae5107598934234"
CAPTION = f"{_HF}/Xenova/vit-gpt2-image-captioning/resolve/077550ae0729f9af280c9d885ea9b0380fc8e815"
E5 = f"{_HF}/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78"
SILERO = "https://github.com/snakers4/silero-vad/raw/57053ec6ef95ab4704d380e3ff5b98c2f093586c"

# Path under models/ -> where it comes from.
PRETRAINED = {
    **{f"qwen2.5-1.5b-directml-int4/{f}": f"{QWEN2}/{f}" for f in (
        "genai_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.onnx", "model.onnx.data")},
    **{f"phi-4-mini-directml-int4/{f}": f"{PHI4}/{f}" for f in (
        "genai_config.json", "config.json", "added_tokens.json", "merges.txt", "vocab.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "model.onnx", "model.onnx.data")},
    "whisper/ggml-base.bin": f"{WHISPER}/ggml-base.bin",
    "onnx/silero_vad_v5.onnx": f"{SILERO}/src/silero_vad/data/silero_vad.onnx",
    "onnx/clip_vit_b32_vision_int8.onnx": f"{CLIP}/onnx/vision_model_uint8.onnx",
    "onnx/mbert_ner_uint8.onnx": f"{NER}/onnx/model_uint8.onnx",
    "onnx/mbert_ner_vocab.txt": f"{NER}/vocab.txt",
    "onnx/mbert_ner_config.json": f"{NER}/config.json",
    "onnx/vit_gpt2_encoder_q8.onnx": f"{CAPTION}/onnx/encoder_model_quantized.onnx",
    "onnx/vit_gpt2_decoder_q8.onnx": f"{CAPTION}/onnx/decoder_model_quantized.onnx",
    "onnx/vit_gpt2_vocab.json": f"{CAPTION}/vocab.json",
    "onnx/vit_gpt2_config.json": f"{CAPTION}/config.json",
    "onnx/multilingual_e5_small_uint8.onnx": f"{E5}/onnx/model_uint8.onnx",
    **{f"qwen3-4b-directml-int4/{f}": f"{QWEN3}/{f}" for f in (
        "genai_config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "model.onnx", "model.onnx.data")},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, sha256: str | None = None, attempts: int = 12) -> None:
    """Fetch url to dest unless it is already there. An interrupted download continues where it stopped."""
    if dest.exists() and dest.stat().st_size > 0:
        if sha256 is None or sha256_file(dest) == sha256:
            print(f"  [ok] {dest.name}", flush=True)
            return
        print(f"  {dest.name} is not the published file. Downloading it again.", flush=True)

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        # Without "identity" the server may compress small files, and then the sizes do not match.
        headers = {"User-Agent": "Kairo-setup", "Accept-Encoding": "identity"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 416:  # the partial file does not fit this download, so start over
                    part.unlink(missing_ok=True)
                    raise IOError("the partial download could not be continued")
                if r.status_code in (401, 403, 404, 410):
                    raise RuntimeError(f"{url} is not available (HTTP {r.status_code}).")
                r.raise_for_status()
                if r.status_code != 206:
                    have = 0
                length = r.headers.get("Content-Length")
                total = have + int(length) if length else 0
                shown = 0
                with part.open("ab" if have else "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        if total > 50e6 and have * 10 // total > shown:
                            shown = have * 10 // total
                            print(f"    {dest.name}: {shown * 10}% of {total / 1e6:,.0f} MB", flush=True)
            if total and have != total:
                raise IOError(f"got {have} of {total} bytes")
        except (requests.RequestException, OSError) as exc:
            print(f"    {dest.name}: attempt {attempt} of {attempts} failed: {exc}", flush=True)
            if attempt < attempts:
                time.sleep(min(10, 2 * attempt))
            continue
        actual = sha256_file(part) if sha256 else None
        if actual != sha256:
            part.unlink()
            raise RuntimeError(f"{dest.name} from {url} is not the file Kairo was tested with "
                               f"(expected SHA-256 {sha256}, got {actual}). It was not installed.")
        part.replace(dest)
        print(f"  Saved {dest.name} ({have / 1e6:,.1f} MB)", flush=True)
        return
    raise RuntimeError(f"Could not download {url} after {attempts} attempts.")


def fetch_pretrained(*prefixes: str) -> None:
    """Download the third-party files whose path starts with one of the prefixes (all of them if none)."""
    for name, url in PRETRAINED.items():
        if name.startswith(prefixes or ("",)):
            download(url, MODELS_DIR / name, PRETRAINED_SHA256.get(name))

    config = MODELS_DIR / "qwen2.5-1.5b-directml-int4" / "genai_config.json"
    if config.exists():
        # ONNX Runtime GenAI 0.14 rejects these two keys.
        data = json.loads(config.read_text(encoding="utf-8"))
        if any([data["model"].pop(key, None) is not None for key in ("bot_token_id", "eot_token_id")]):
            config.write_text(json.dumps(data, indent=4), encoding="utf-8")


def install_helpers() -> None:
    manifest = json.loads((MODELS_DIR / PUBLISHED).read_text(encoding="utf-8"))
    published = {entry["file"]: entry["sha256"] for entry in manifest["models"]}
    if not (MODELS_DIR / LOCAL).exists():
        for name in HELPERS:
            download(f"{HELPERS_URL}/{Path(name).name}", MODELS_DIR / name, published[name])
        return

    local = {entry["file"]: entry["sha256"] for entry in load_manifest(MODELS_DIR)["models"]}
    print(f"  This PC has its own model list ({LOCAL}), so its helper models are kept.", flush=True)
    for name in HELPERS:
        path = MODELS_DIR / name
        if not path.exists() or sha256_file(path) != local.get(name):
            raise RuntimeError(f"{name} is missing or does not match {LOCAL}. To return to the published models, "
                               f"delete models\\{LOCAL} and run Setup-Kairo.ps1 again.")


def main() -> None:
    from upgrade_pretrained_and_sign import ensure_clip_concepts
    from upgrade_v3_rag_model import ensure_e5_vocab

    install_helpers()
    fetch_pretrained()
    ensure_clip_concepts()
    ensure_e5_vocab()
    print("All model files are in place.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        sys.exit(f"\n{exc}")
