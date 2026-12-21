"""
Downloads real pretrained multimodal ONNX models & signs models/manifest.json with ECDSA P-256:
  1. Silero VAD v5 ONNX (2.2 MB) — production speech activity detector (16 kHz, 512-sample windows)
  2. CLIP ViT-B/32 Vision INT8 ONNX (88.6 MB) — zero-shot visual understanding of screenshots,
     charts, code IDEs, UI dialogs, architecture diagrams, tables, and hand-drawn sketches
  3. Precomputes normalized CLIP text embeddings for 28 rich desktop/visual/sketch concepts
     using CLIP ViT-B/32 text_model_int8.onnx so C# runs zero-shot visual semantic tagging in 1 pass
  4. Generates ECDSA P-256 signing keypair (models/signing_private.pem [gitignored] +
     models/manifest_pubkey.pem [tracked]) and writes models/manifest.sig
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnxruntime as ort
import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
ONNX_DIR = MODELS_DIR / "onnx"
ONNX_DIR.mkdir(parents=True, exist_ok=True)

SILERO_URL = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
CLIP_VISION_URL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_uint8.onnx"
CLIP_TEXT_URL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/text_model_int8.onnx"
CLIP_VOCAB_URL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/vocab.json"
CLIP_MERGES_URL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/merges.txt"

VISUAL_CONCEPTS = [
    ("code_editor_ide", "a screenshot of a source code editor or programming IDE with syntax highlighted code"),
    ("terminal_console", "a screenshot of a command line terminal or PowerShell console output"),
    ("error_dialog_stacktrace", "a computer error popup dialog box or exception stack trace"),
    ("bar_or_line_chart", "a data visualization bar chart, line graph, or benchmark performance plot"),
    ("architecture_diagram", "a software architecture diagram or flowchart with connected boxes and arrows"),
    ("spreadsheet_table", "a spreadsheet grid, data table, or financial columns and rows"),
    ("document_article", "a dense text document, PDF page, research paper, or technical article"),
    ("email_or_chat", "an email inbox, business message, or team chat conversation window"),
    ("slide_presentation", "a business presentation slide deck with bullet points and headings"),
    ("web_dashboard_ui", "a web browser application interface, dashboard, or settings form"),
    ("japanese_text_page", "a document or web page containing Japanese kanji and kana characters"),
    ("ui_wireframe_sketch", "a hand-drawn UI wireframe, box layout, or diagram sketch"),
    ("math_equation_formula", "mathematical equations, formulas, or scientific notation"),
    ("photo_laptop_desk", "a real photograph of a laptop computer, keyboard, or office desk"),
    ("photo_whiteboard", "a photograph of a whiteboard with marker drawings and notes"),
    ("photo_person_meeting", "a photograph of a person, video call, or meeting room"),
    ("handwritten_notes", "handwritten notes, ink strokes, or pen annotations on a canvas"),
    ("circle_or_highlight_mark", "a hand-drawn circle, oval highlight, or loop gesture"),
    ("arrow_connector_mark", "a hand-drawn arrow pointing to something or connecting items"),
    ("crossout_delete_mark", "a hand-drawn X mark or cross-out deletion stroke"),
    ("checkmark_approval_mark", "a hand-drawn checkmark or tick approval symbol"),
    ("question_mark_sketch", "a hand-drawn question mark symbol asking for explanation"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, label: str) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {label} ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"  Downloading {label}...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 120)) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    print(f"  Saved {label} ({dest.stat().st_size / 1e6:.2f} MB)")


# Minimal CLIP BPE tokenizer (exact OpenAI CLIP byte-level BPE for short concept prompts)
def bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class ClipBpeTokenizer:
    def __init__(self, vocab_path: Path, merges_path: Path):
        self.encoder: Dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
        merges = merges_path.read_text(encoding="utf-8").splitlines()[1 : 49152 - 256 - 2 + 1]
        self.bpe_ranks = {tuple(m.split()): i for i, m in enumerate(merges)}
        self.byte_encoder = bytes_to_unicode()
        self.cache: Dict[str, str] = {"<|startoftext|>": "<|startoftext|>", "<|endoftext|>": "<|endoftext|>"}
        self.pat = re.compile(r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]+|[0-9]|[^\s\w]+", re.IGNORECASE)
        self.sot = self.encoder["<|startoftext|>"]
        self.eot = self.encoder["<|endoftext|>"]

    def bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
        res = " ".join(word)
        self.cache[token] = res
        return res

    def encode(self, text: str, context_len: int = 77) -> np.ndarray:
        text = re.sub(r"\s+", " ", text.strip()).lower()
        ids = [self.sot]
        for tok in self.pat.findall(text):
            enc = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
            ids.extend(self.encoder[bpe_tok] for bpe_tok in self.bpe(enc).split(" "))
        ids = ids[: context_len - 1] + [self.eot]
        arr = np.zeros((context_len,), dtype=np.int64)
        arr[: len(ids)] = ids
        return arr


def precompute_clip_concept_embeddings(text_model_path: Path, vocab_path: Path, merges_path: Path, out_path: Path) -> None:
    print("  Precomputing CLIP ViT-B/32 zero-shot text embeddings for 22 visual concepts...")
    tok = ClipBpeTokenizer(vocab_path, merges_path)
    sess = ort.InferenceSession(str(text_model_path), providers=["CPUExecutionProvider"])
    input_names = [i.name for i in sess.get_inputs()]
    output_names = [o.name for o in sess.get_outputs()]
    print(f"    CLIP text inputs={input_names}, outputs={output_names}")

    ids = np.stack([tok.encode(prompt) for _, prompt in VISUAL_CONCEPTS], axis=0)
    feeds = {"input_ids": ids}
    if "attention_mask" in input_names:
        feeds["attention_mask"] = (ids != 0).astype(np.int64)

    outs = sess.run(None, feeds)
    # Pick the [N, 512] text_embeds output
    emb = next(o for o in outs if o.ndim == 2 and o.shape[1] == 512)
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
    emb = (emb / norms).astype(np.float32)

    payload = {
        "model": "Xenova/clip-vit-base-patch32",
        "embedding_dim": 512,
        "concepts": [
            {"id": cid, "description": desc, "embedding": [round(float(x), 6) for x in emb[i]]}
            for i, (cid, desc) in enumerate(VISUAL_CONCEPTS)
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  Saved {len(VISUAL_CONCEPTS)} CLIP text concept embeddings -> {out_path}")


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

    manifest_bytes = manifest_path.read_bytes()
    signature = private_key.sign(manifest_bytes, ec.ECDSA(hashes.SHA256()))
    sig_path.write_text(base64.b64encode(signature).decode("ascii"), encoding="ascii")
    print(f"  Signed manifest.json with ECDSA P-256 -> {sig_path.name} (pubkey: {pub_path.name})")


def main():
    silero_path = ONNX_DIR / "silero_vad_v5.onnx"
    clip_vision_path = ONNX_DIR / "clip_vit_b32_vision_int8.onnx"
    clip_text_tmp = ONNX_DIR / "_clip_text_int8.onnx"
    clip_vocab_tmp = ONNX_DIR / "_clip_vocab.json"
    clip_merges_tmp = ONNX_DIR / "_clip_merges.txt"
    concepts_path = ONNX_DIR / "clip_visual_concepts.json"

    download(SILERO_URL, silero_path, "Silero VAD v5 ONNX")
    download(CLIP_VISION_URL, clip_vision_path, "CLIP ViT-B/32 Vision INT8 ONNX")

    if not concepts_path.exists():
        download(CLIP_TEXT_URL, clip_text_tmp, "CLIP ViT-B/32 Text INT8 ONNX (temp for embedding precompute)")
        download(CLIP_VOCAB_URL, clip_vocab_tmp, "CLIP vocab.json")
        download(CLIP_MERGES_URL, clip_merges_tmp, "CLIP merges.txt")
        precompute_clip_concept_embeddings(clip_text_tmp, clip_vocab_tmp, clip_merges_tmp, concepts_path)
        for tmp in (clip_text_tmp, clip_vocab_tmp, clip_merges_tmp):
            if tmp.exists():
                tmp.unlink()

    # Inspect Silero VAD & CLIP Vision I/O tensor names so C# matches 100%
    s_vad = ort.InferenceSession(str(silero_path), providers=["CPUExecutionProvider"])
    print("  Silero VAD inputs:", [(i.name, i.shape, i.type) for i in s_vad.get_inputs()])
    print("  Silero VAD outputs:", [(o.name, o.shape, o.type) for o in s_vad.get_outputs()])
    s_clip = ort.InferenceSession(str(clip_vision_path), providers=["CPUExecutionProvider"])
    print("  CLIP Vision inputs:", [(i.name, i.shape, i.type) for i in s_clip.get_inputs()])
    print("  CLIP Vision outputs:", [(o.name, o.shape, o.type) for o in s_clip.get_outputs()])

    # Update manifest.json with both pretrained models
    manifest_path = MODELS_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = [m for m in manifest["models"] if m["id"] not in ("silero-vad-v5", "clip-vit-b32-vision-int8")]
    models.extend([
        {
            "id": "silero-vad-v5",
            "family": "silero_vad",
            "version": "5.0.0",
            "precision": "FP32",
            "file": "onnx/silero_vad_v5.onnx",
            "sha256": sha256_file(silero_path),
            "size_bytes": silero_path.stat().st_size,
            "preferred_ep": "CPU",
            "fallback_model_id": "audio-vad-int8",
            "slo_p95_latency_ms": 5.0,
            "slo_max_ram_mb": 24.0,
            "metrics": {"pretrained": True, "sample_rate": 16000, "window_samples": 512},
        },
        {
            "id": "clip-vit-b32-vision-int8",
            "family": "clip_vision",
            "version": "1.0.0",
            "precision": "INT8",
            "file": "onnx/clip_vit_b32_vision_int8.onnx",
            "sha256": sha256_file(clip_vision_path),
            "size_bytes": clip_vision_path.stat().st_size,
            "preferred_ep": "CPU",
            "fallback_model_id": "vision-resnet18-int8",
            "slo_p95_latency_ms": 95.0,
            "slo_max_ram_mb": 220.0,
            "metrics": {"pretrained": True, "concepts": len(VISUAL_CONCEPTS), "embedding_dim": 512},
        },
    ])
    manifest["catalog_version"] = "1.2.0"
    manifest["models"] = models
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Cryptographically sign manifest.json using ECDSA P-256
    sign_manifest(manifest_path)
    print(f"\nDone! Manifest v1.2.0 ({len(models)} models) updated and ECDSA-signed.")


if __name__ == "__main__":
    main()
