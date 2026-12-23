"""
Kairo Model Setup, Export, Quantization & Manifest Generator.

Sets up all local on-device AI models used by Kairo:
  1. Phi-3.5-mini-instruct ONNX INT4 AWQ (DirectML GPU + CPU compatible via ONNX Runtime GenAI)
  2. Whisper base multilingual (ggml-base.bin) for local offline English/Japanese speech-to-text
  3. Auxiliary ONNX FP32 + INT8 quantized pairs (trained/exported reproducibly):
       - intent_router (Transformer encoder: intent, sensitivity, complexity estimation)
       - ink_gesture_cnn (64x64 sketch/ink gesture classifier)
       - audio_vad_cnn (40x48 log-mel voice activity & acoustic detector)
       - vision_resnet18 (Pretrained ImageNet ResNet-18 for screen/camera scene tagging & DirectML profiling)

Generates models/manifest.local.json with SHA-256 checksums, sizes, versions, and SLO budgets.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(8, os.cpu_count() or 4))

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
ONNX_DIR = MODELS_DIR / "onnx"
QWEN_DIR = MODELS_DIR / "qwen2.5-1.5b-directml-int4"
PHI4_DIR = MODELS_DIR / "phi-4-mini-directml-int4"
WHISPER_DIR = MODELS_DIR / "whisper"

for d in (ONNX_DIR, QWEN_DIR, PHI4_DIR, WHISPER_DIR):
    d.mkdir(parents=True, exist_ok=True)

QWEN_BASE_URL = "https://huggingface.co/keystone-systems/Qwen2.5-1.5B-Instruct-onnx-dml-int4/resolve/main"
QWEN_FILES = [
    "genai_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.onnx",
    "model.onnx.data",
]

PHI4_BASE_URL = "https://huggingface.co/microsoft/Phi-4-mini-instruct-onnx/resolve/main/gpu/gpu-int4-rtn-block-32"
PHI4_FILES = [
    "genai_config.json",
    "config.json",
    "added_tokens.json",
    "merges.txt",
    "vocab.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "model.onnx",
    "model.onnx.data",
]

WHISPER_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin"

INTENT_LABELS = [
    "summarize",
    "rewrite_polish",
    "explain_code",
    "translate_en_ja",
    "extract_tasks",
    "troubleshoot",
    "visual_qa",
    "general_chat",
]

SENSITIVITY_LABELS = ["public", "private", "sensitive_pii"]

INK_LABELS = [
    "circle_highlight",
    "crossout_delete",
    "arrow_connect",
    "checkmark_ok",
    "question_explain",
    "table_grid",
    "freehand_note",
]

AUDIO_LABELS = ["silence", "ambient_noise", "speech"]
MAX_SEQ_LEN = 48


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, label: str, max_retries: int = 12) -> None:
    expected = 0
    try:
        head = requests.head(url, allow_redirects=True, timeout=20)
        expected = int(head.headers.get("Content-Length", "0"))
    except Exception:
        pass

    if dest.exists() and dest.stat().st_size > 0:
        if expected == 0 or dest.stat().st_size == expected:
            print(f"    [cached] {label} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            return

    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, max_retries + 1):
        existing = tmp.stat().st_size if tmp.exists() else 0
        if expected > 0 and existing >= expected:
            tmp.replace(dest)
            print(f"    Saved {label} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            return

        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        if existing > 0:
            print(f"    Resuming {label} from {existing / 1e6:.1f} MB (attempt {attempt})...", flush=True)
        else:
            print(f"    Downloading {label} ...", flush=True)

        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 416 and expected > 0 and existing >= expected:
                    tmp.replace(dest)
                    return
                r.raise_for_status()
                mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
                downloaded = existing if mode == "ab" else 0
                total = expected if expected > 0 else (downloaded + int(r.headers.get("Content-Length", "0")))
                last_pct = int(100 * downloaded / total) - 5 if total > 0 else -10
                with tmp.open(mode) as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total > 0:
                                pct = int(100 * downloaded / total)
                                if pct >= last_pct + 10:
                                    print(f"      {label}: {pct}% ({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB)", flush=True)
                                    last_pct = pct
            if expected == 0 or tmp.stat().st_size >= expected:
                tmp.replace(dest)
                print(f"    Saved {label} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
                return
        except Exception as exc:
            print(f"    [retry {attempt}/{max_retries}] {label}: {exc}", flush=True)
            time.sleep(min(10, 2 * attempt))

    raise RuntimeError(f"Failed to download {label} after {max_retries} attempts.")


def tokenize_text(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_@#\$%\.-]+|[\u3040-\u30ff\u4e00-\u9fff]+", text.lower())


# ---------------------------------------------------------------------------
# 1. Intent + Sensitivity + Complexity Router Transformer
# ---------------------------------------------------------------------------

INTENT_SEEDS: Dict[str, List[str]] = {
    "summarize": [
        "summarize this article into three concise bullet points",
        "give me a short tldr of this document and meeting notes",
        "condense these paragraphs into key takeaways",
        "要約してください 長いドキュメントのポイントをまとめて",
        "create an executive summary of this pdf section",
        "distill this report into main conclusions and risks",
    ],
    "rewrite_polish": [
        "rewrite this email so it sounds polite and professional",
        "polish this message for clarity and better grammar",
        "make this reply shorter and more natural",
        "文章をより丁寧で自然な表現に書き直してください",
        "rephrase this paragraph for a clear status update",
        "draft a concise friendly follow up message",
    ],
    "explain_code": [
        "explain what this csharp async function and named pipe code does",
        "debug this null reference exception and stack trace in dotnet",
        "why is this python onnx runtime session leaking memory",
        "review this sql query and optimize its execution plan",
        "refactor this class to be thread safe and cleaner",
        "explain this compiler error and how to fix it",
    ],
    "translate_en_ja": [
        "translate this english paragraph into natural business japanese",
        "translate this japanese text into clear english",
        "日本語に翻訳してください this error message and release note",
        "英語に翻訳してください 明日の会議の資料を共有します",
        "convert these japanese notes to polite english",
        "翻訳お願いします technical specification and product overview",
    ],
    "extract_tasks": [
        "extract all action items owners and deadlines from this text",
        "turn these messy notes into a clean todo checklist",
        "list every follow up task and due date mentioned here",
        "タスクと期限を箇条書きで抽出してください",
        "pull out deliverables blockers and next steps from the chat",
        "create a structured action plan from these notes",
    ],
    "troubleshoot": [
        "why is my laptop battery draining quickly and fan running loud",
        "gpu directml driver error after windows update how to fix",
        "wifi disconnected check offline local mode diagnostics",
        "high ram usage and slow performance in windows service",
        "microphone input not detected during voice recording",
        "screen capture failed check permissions and display scaling",
    ],
    "visual_qa": [
        "what is shown in this screenshot and explain the error dialog",
        "read the text in this snipped image and explain it",
        "analyze this diagram and flowchart i sketched",
        "describe this chart and summarize the numbers from the screen",
        "inspect this ui layout capture and identify issues",
        "explain the circled region on this page",
    ],
    "general_chat": [
        "compare directml versus cuda for windows on device inference",
        "what is the difference between int4 and int8 quantization",
        "give me five tips for better focus while working from home",
        "how does a transformer kv cache reduce latency",
        "brainstorm names for a fast local windows productivity app",
        "explain how named pipes work on windows",
    ],
}

SENS_MODIFIERS = {
    "public": ["", "public docs", "open source", "general question", "published article"],
    "private": ["internal notes", "team draft", "work memo", "private project roadmap", "社内資料"],
    "sensitive_pii": [
        "ssn 123-45-6789 payroll record confidential",
        "api key sk-live-9876543210abcdef secret token password",
        "credit card 4532-1988-7712-3041 invoice billing",
        "personal email kenji.sato@example.co.jp phone 090-1234-5678",
        "confidential nda restricted 社外秘 個人情報 パスワード",
        "passport number medical record private credentials",
    ],
}


class IntentRouterTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.randn(1, MAX_SEQ_LEN, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256, dropout=0.1, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.intent_head = nn.Linear(d_model, len(INTENT_LABELS))
        self.sens_head = nn.Linear(d_model, len(SENSITIVITY_LABELS))
        self.comp_head = nn.Sequential(nn.Linear(d_model, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, input_ids: torch.Tensor):
        mask = (input_ids != 0).float().unsqueeze(-1)
        x = self.embedding(input_ids) + self.pos_emb[:, : input_ids.size(1), :]
        x = self.norm(self.encoder(x))
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.intent_head(pooled), self.sens_head(pooled), self.comp_head(pooled).squeeze(-1)


def build_intent_router() -> Tuple[List[Dict], Dict[str, int]]:
    print("[1/5] Training & Quantizing Intent + Privacy Router Transformer...")
    texts, y_int, y_sen, y_cmp = [], [], [], []
    for idx, name in enumerate(INTENT_LABELS):
        for i in range(360):
            base = random.choice(INTENT_SEEDS[name])
            s_idx = i % 3
            mod = random.choice(SENS_MODIFIERS[SENSITIVITY_LABELS[s_idx]])
            r = random.random()
            if r < 0.35:
                extra = "detailed architecture tradeoffs edge cases comprehensive deep dive"
                comp = min(1.0, max(0.68, 0.82 + random.uniform(-0.1, 0.14)))
            elif r < 0.70:
                extra = ""
                comp = min(1.0, max(0.25, 0.48 + random.uniform(-0.12, 0.12)))
            else:
                extra = "quick short brief one line"
                comp = min(1.0, max(0.08, 0.22 + random.uniform(-0.1, 0.1)))
            words = f"{base} {mod} {extra}".strip().split()
            if len(words) > 6 and random.random() < 0.2:
                words.pop(random.randint(0, len(words) - 1))
            texts.append(" ".join(words))
            y_int.append(idx)
            y_sen.append(s_idx)
            y_cmp.append(comp)

    order = list(range(len(texts)))
    random.shuffle(order)
    texts = [texts[i] for i in order]
    yi = np.array([y_int[i] for i in order], dtype=np.int64)
    ys = np.array([y_sen[i] for i in order], dtype=np.int64)
    yc = np.array([y_cmp[i] for i in order], dtype=np.float32)

    counts: Dict[str, int] = {}
    for t in texts:
        for tok in tokenize_text(t):
            counts[tok] = counts.get(tok, 0) + 1
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:2046]:
        vocab[tok] = len(vocab)

    X = np.zeros((len(texts), MAX_SEQ_LEN), dtype=np.int64)
    for i, t in enumerate(texts):
        for j, tok in enumerate(tokenize_text(t)[:MAX_SEQ_LEN]):
            X[i, j] = vocab.get(tok, 1)

    split = int(len(X) * 0.8)
    ds = TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(yi[:split]), torch.from_numpy(ys[:split]), torch.from_numpy(yc[:split]))
    model = IntentRouterTransformer(len(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    model.train()
    for _ in range(12):
        for bx, bi, bs, bc in DataLoader(ds, batch_size=64, shuffle=True):
            opt.zero_grad()
            li, ls, pc = model(bx)
            (F.cross_entropy(li, bi) + F.cross_entropy(ls, bs) + 0.5 * F.mse_loss(pc, bc)).backward()
            opt.step()

    model.eval()
    fp32 = ONNX_DIR / "intent_router_fp32.onnx"
    int8 = ONNX_DIR / "intent_router_int8.onnx"
    torch.onnx.export(
        model,
        (torch.ones((1, MAX_SEQ_LEN), dtype=torch.int64),),
        str(fp32),
        input_names=["input_ids"],
        output_names=["intent_logits", "sensitivity_logits", "complexity_score"],
        dynamic_axes={"input_ids": {0: "batch"}, "intent_logits": {0: "batch"}, "sensitivity_logits": {0: "batch"}, "complexity_score": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)

    X_val, yi_val, ys_val = X[split:], yi[split:], ys[split:]
    def eval_m(p: Path):
        s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        li, ls, _ = s.run(None, {"input_ids": X_val})
        return round(float((li.argmax(1) == yi_val).mean()), 4), round(float((ls.argmax(1) == ys_val).mean()), 4)

    fi, fs = eval_m(fp32)
    qi, qs = eval_m(int8)
    print(f"    FP32 intent={fi}, sens={fs} | INT8 intent={qi}, sens={qs}")

    return [
        {
            "id": "intent-router-fp32", "family": "intent_router", "version": "1.0.0", "precision": "FP32",
            "file": "onnx/intent_router_fp32.onnx", "sha256": sha256_file(fp32), "size_bytes": fp32.stat().st_size,
            "preferred_ep": "DirectML", "fallback_model_id": "intent-router-int8",
            "slo_p95_latency_ms": 20.0, "slo_max_ram_mb": 120.0,
            "metrics": {"intent_accuracy": fi, "sensitivity_accuracy": fs},
        },
        {
            "id": "intent-router-int8", "family": "intent_router", "version": "1.0.0", "precision": "INT8",
            "file": "onnx/intent_router_int8.onnx", "sha256": sha256_file(int8), "size_bytes": int8.stat().st_size,
            "preferred_ep": "CPU", "fallback_model_id": None,
            "slo_p95_latency_ms": 12.0, "slo_max_ram_mb": 60.0,
            "metrics": {"intent_accuracy": qi, "sensitivity_accuracy": qs},
        },
    ], vocab


# ---------------------------------------------------------------------------
# 2. Ink Gesture CNN (64x64)
# ---------------------------------------------------------------------------

def draw_line(img: np.ndarray, x0: float, y0: float, x1: float, y1: float, thickness: float = 1.6):
    steps = max(int(math.hypot(x1 - x0, y1 - y0) * 2), 8)
    h, w = img.shape
    r = int(math.ceil(thickness))
    for x, y in zip(np.linspace(x0, x1, steps), np.linspace(y0, y1, steps)):
        ix, iy = int(round(x)), int(round(y))
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                nx, ny = ix + dx, iy + dy
                if 0 <= nx < w and 0 <= ny < h:
                    dist = math.hypot(dx, dy)
                    if dist <= thickness:
                        img[ny, nx] = max(img[ny, nx], 1.0 - 0.35 * (dist / max(thickness, 0.1)))


def synth_ink(c: int) -> np.ndarray:
    img = np.zeros((64, 64), dtype=np.float32)
    cx, cy = 32 + random.uniform(-6, 6), 32 + random.uniform(-6, 6)
    s, th = random.uniform(14, 22), random.uniform(1.4, 2.3)
    if c == 0:  # circle
        rx, ry = s * random.uniform(0.8, 1.2), s * random.uniform(0.75, 1.15)
        pts = [(cx + rx * math.cos(2 * math.pi * k / 32), cy + ry * math.sin(2 * math.pi * k / 32)) for k in range(33)]
        for a, b in zip(pts[:-1], pts[1:]):
            draw_line(img, a[0], a[1], b[0], b[1], th)
    elif c == 1:  # crossout
        draw_line(img, cx - s, cy - s, cx + s, cy + s, th)
        draw_line(img, cx + s, cy - s, cx - s, cy + s, th)
    elif c == 2:  # arrow
        ang = random.choice([0, math.pi / 2, math.pi, -math.pi / 2]) + random.uniform(-0.25, 0.25)
        x0, y0, x1, y1 = cx - s * math.cos(ang), cy - s * math.sin(ang), cx + s * math.cos(ang), cy + s * math.sin(ang)
        draw_line(img, x0, y0, x1, y1, th)
        for da in (2.5, -2.5):
            draw_line(img, x1, y1, x1 + 0.45 * s * math.cos(ang + da), y1 + 0.45 * s * math.sin(ang + da), th)
    elif c == 3:  # checkmark
        draw_line(img, cx - 0.85 * s, cy + 0.05 * s, cx - 0.2 * s, cy + 0.75 * s, th)
        draw_line(img, cx - 0.2 * s, cy + 0.75 * s, cx + 0.95 * s, cy - 0.75 * s, th)
    elif c == 4:  # question mark
        pts = [(cx + 0.45 * s * math.cos(math.pi * (1.15 - 1.35 * k / 16.0)),
                cy - 0.45 * s - 0.42 * s * math.sin(math.pi * (1.15 - 1.35 * k / 16.0))) for k in range(17)]
        pts.append((cx, cy + 0.25 * s))
        for a, b in zip(pts[:-1], pts[1:]):
            draw_line(img, a[0], a[1], b[0], b[1], th)
        draw_line(img, cx, cy + 0.65 * s, cx + 1, cy + 0.72 * s, th + 0.6)
    elif c == 5:  # table grid
        x0, x1, y0, y1 = cx - s, cx + s, cy - 0.85 * s, cy + 0.85 * s
        for t in (0.0, 0.35, 0.7, 1.0):
            draw_line(img, x0, y0 + t * (y1 - y0), x1, y0 + t * (y1 - y0), th * 0.9)
        for t in (0.0, 0.5, 1.0):
            draw_line(img, x0 + t * (x1 - x0), y0, x0 + t * (x1 - x0), y1, th * 0.9)
    else:  # freehand note
        for row in (-0.55, 0.0, 0.55):
            pts = [(cx - 0.95 * s + 1.9 * s * (k / 11.0), cy + row * s + random.uniform(-3.8, 3.8)) for k in range(12)]
            for a, b in zip(pts[:-1], pts[1:]):
                draw_line(img, a[0], a[1], b[0], b[1], th * 0.85)
    return np.clip(img + np.random.normal(0.0, 0.03, img.shape).astype(np.float32), 0.0, 1.0)


class InkGestureCnn(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, 3, 2, 1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.Conv2d(24, 48, 3, 2, 1), nn.BatchNorm2d(48), nn.ReLU(),
            nn.Conv2d(48, 96, 3, 2, 1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.Conv2d(96, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, len(INK_LABELS)),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)


def build_ink_cnn() -> List[Dict]:
    print("[2/5] Training & Quantizing Ink Gesture CNN...")
    xs, ys = [], []
    for c in range(len(INK_LABELS)):
        for _ in range(280):
            xs.append(synth_ink(c)[None, :, :])
            ys.append(c)
    idx = np.random.permutation(len(xs))
    X, y = np.stack(xs)[idx], np.array(ys, dtype=np.int64)[idx]
    split = int(len(X) * 0.8)
    model = InkGestureCnn()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    model.train()
    for _ in range(11):
        for bx, by in DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(y[:split])), batch_size=64, shuffle=True):
            opt.zero_grad()
            F.cross_entropy(model(bx), by).backward()
            opt.step()
    model.eval()
    fp32, int8 = ONNX_DIR / "ink_gesture_fp32.onnx", ONNX_DIR / "ink_gesture_int8.onnx"
    torch.onnx.export(model, (torch.zeros((1, 1, 64, 64)),), str(fp32), input_names=["ink_image"], output_names=["gesture_logits"],
                      dynamic_axes={"ink_image": {0: "batch"}, "gesture_logits": {0: "batch"}}, opset_version=17, dynamo=False)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)
    acc = lambda p: round(float((ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, {"ink_image": X[split:]})[0].argmax(1) == y[split:]).mean()), 4)
    fa, qa = acc(fp32), acc(int8)
    print(f"    FP32 acc={fa} | INT8 acc={qa}")
    return [
        {"id": "ink-gesture-fp32", "family": "ink_gesture", "version": "1.0.0", "precision": "FP32", "file": "onnx/ink_gesture_fp32.onnx",
         "sha256": sha256_file(fp32), "size_bytes": fp32.stat().st_size, "preferred_ep": "DirectML", "fallback_model_id": "ink-gesture-int8",
         "slo_p95_latency_ms": 10.0, "slo_max_ram_mb": 48.0, "metrics": {"accuracy": fa}},
        {"id": "ink-gesture-int8", "family": "ink_gesture", "version": "1.0.0", "precision": "INT8", "file": "onnx/ink_gesture_int8.onnx",
         "sha256": sha256_file(int8), "size_bytes": int8.stat().st_size, "preferred_ep": "CPU", "fallback_model_id": None,
         "slo_p95_latency_ms": 6.0, "slo_max_ram_mb": 32.0, "metrics": {"accuracy": qa}},
    ]


# ---------------------------------------------------------------------------
# 3. Audio VAD CNN (40x48 log-mel)
# ---------------------------------------------------------------------------

class AudioVadCnn(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
        )
        self.cls = nn.Linear(64, len(AUDIO_LABELS))
        self.vad = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())

    def forward(self, mel: torch.Tensor):
        f = self.net(mel)
        return self.cls(f), self.vad(f).squeeze(-1)


def build_audio_vad() -> List[Dict]:
    print("[3/5] Training & Quantizing Audio VAD CNN...")
    xs, ys, vs = [], [], []
    t = np.linspace(0, 1, 48, dtype=np.float32)
    for c in range(3):
        for _ in range(320):
            spec = np.zeros((40, 48), dtype=np.float32)
            if c == 0:
                spec += np.random.uniform(0, 0.05, spec.shape).astype(np.float32)
                vad = 0.0
            elif c == 1:
                spec += np.linspace(0.32, 0.14, 40, dtype=np.float32)[:, None] + np.random.normal(0, 0.05, spec.shape).astype(np.float32)
                vad = 0.0
            else:
                env = 0.4 + 0.5 * np.sin(2 * math.pi * random.uniform(1.5, 4.0) * t + random.uniform(0, 3.14)) ** 2
                for fb in (random.randint(4, 8), random.randint(13, 19), random.randint(22, 29)):
                    spec[fb - 2 : fb + 3, :] += 0.6 * env[None, :]
                spec += np.random.normal(0.05, 0.04, spec.shape).astype(np.float32)
                vad = 1.0
            xs.append(np.clip(spec, 0, 1)[None, :, :])
            ys.append(c)
            vs.append(vad)
    idx = np.random.permutation(len(xs))
    X, y, v = np.stack(xs)[idx], np.array(ys, dtype=np.int64)[idx], np.array(vs, dtype=np.float32)[idx]
    split = int(len(X) * 0.8)
    model = AudioVadCnn()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3)
    model.train()
    for _ in range(9):
        for bx, by, bv in DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(y[:split]), torch.from_numpy(v[:split])), batch_size=64, shuffle=True):
            opt.zero_grad()
            lc, pv = model(bx)
            (F.cross_entropy(lc, by) + F.binary_cross_entropy(pv, bv)).backward()
            opt.step()
    model.eval()
    fp32, int8 = ONNX_DIR / "audio_vad_fp32.onnx", ONNX_DIR / "audio_vad_int8.onnx"
    torch.onnx.export(model, (torch.zeros((1, 1, 40, 48)),), str(fp32), input_names=["mel_spectrogram"], output_names=["audio_logits", "vad_probability"],
                      dynamic_axes={"mel_spectrogram": {0: "batch"}, "audio_logits": {0: "batch"}, "vad_probability": {0: "batch"}}, opset_version=17, dynamo=False)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)
    eval_a = lambda p: round(float((ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, {"mel_spectrogram": X[split:]})[0].argmax(1) == y[split:]).mean()), 4)
    fa, qa = eval_a(fp32), eval_a(int8)
    print(f"    FP32 acc={fa} | INT8 acc={qa}")
    return [
        {"id": "audio-vad-fp32", "family": "audio_vad", "version": "1.0.0", "precision": "FP32", "file": "onnx/audio_vad_fp32.onnx",
         "sha256": sha256_file(fp32), "size_bytes": fp32.stat().st_size, "preferred_ep": "CPU", "fallback_model_id": "audio-vad-int8",
         "slo_p95_latency_ms": 8.0, "slo_max_ram_mb": 32.0, "metrics": {"accuracy": fa}},
        {"id": "audio-vad-int8", "family": "audio_vad", "version": "1.0.0", "precision": "INT8", "file": "onnx/audio_vad_int8.onnx",
         "sha256": sha256_file(int8), "size_bytes": int8.stat().st_size, "preferred_ep": "CPU", "fallback_model_id": None,
         "slo_p95_latency_ms": 5.0, "slo_max_ram_mb": 24.0, "metrics": {"accuracy": qa}},
    ]


# ---------------------------------------------------------------------------
# 4. Pretrained Vision ResNet-18 (FP32 + INT8)
# ---------------------------------------------------------------------------

def build_vision_resnet() -> List[Dict]:
    print("[4/5] Exporting Pretrained Vision ResNet-18 (FP32 + INT8)...")
    import torchvision.models as tv
    model = tv.resnet18(weights=tv.ResNet18_Weights.DEFAULT)
    model.eval()
    fp32, int8 = ONNX_DIR / "vision_resnet18_fp32.onnx", ONNX_DIR / "vision_resnet18_int8.onnx"
    torch.onnx.export(model, (torch.randn((1, 3, 224, 224)),), str(fp32), input_names=["rgb_image"], output_names=["imagenet_logits"],
                      dynamic_axes={"rgb_image": {0: "batch"}, "imagenet_logits": {0: "batch"}}, opset_version=17, dynamo=False)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)
    rng = np.random.default_rng(SEED)
    sample = rng.standard_normal((4, 3, 224, 224)).astype(np.float32)
    o1 = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"]).run(None, {"rgb_image": sample})[0]
    o2 = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"]).run(None, {"rgb_image": sample})[0]
    cos = round(float(np.mean(np.sum(o1 * o2, axis=1) / (np.linalg.norm(o1, axis=1) * np.linalg.norm(o2, axis=1) + 1e-8))), 4)
    print(f"    FP32={fp32.stat().st_size/1e6:.1f}MB | INT8={int8.stat().st_size/1e6:.1f}MB | cos_sim={cos}")
    return [
        {"id": "vision-resnet18-fp32", "family": "vision_scene", "version": "1.0.0", "precision": "FP32", "file": "onnx/vision_resnet18_fp32.onnx",
         "sha256": sha256_file(fp32), "size_bytes": fp32.stat().st_size, "preferred_ep": "DirectML", "fallback_model_id": "vision-resnet18-int8",
         "slo_p95_latency_ms": 50.0, "slo_max_ram_mb": 260.0, "metrics": {"fp32_int8_cosine_sim": cos}},
        {"id": "vision-resnet18-int8", "family": "vision_scene", "version": "1.0.0", "precision": "INT8", "file": "onnx/vision_resnet18_int8.onnx",
         "sha256": sha256_file(int8), "size_bytes": int8.stat().st_size, "preferred_ep": "CPU", "fallback_model_id": None,
         "slo_p95_latency_ms": 40.0, "slo_max_ram_mb": 160.0, "metrics": {"fp32_int8_cosine_sim": cos}},
    ]


# ---------------------------------------------------------------------------
# 5. Download Phi-3.5-mini-instruct ONNX INT4 DirectML & Whisper ggml-base.bin
# ---------------------------------------------------------------------------

def download_foundation_models() -> List[Dict]:
    print("[5/5] Downloading Qwen2.5-1.5B (Fast DML), Phi-4-mini (Smart DML), and Whisper Base...")
    for fname in QWEN_FILES:
        download_file(f"{QWEN_BASE_URL}/{fname}", QWEN_DIR / fname, f"Qwen2.5-1.5B/{fname}")

    # Strip non-standard keys unsupported by ONNX Runtime GenAI 0.14+ schema
    qwen_cfg_path = QWEN_DIR / "genai_config.json"
    qwen_cfg = json.loads(qwen_cfg_path.read_text(encoding="utf-8"))
    for k in ("bot_token_id", "eot_token_id"):
        qwen_cfg.get("model", {}).pop(k, None)
    qwen_cfg_path.write_text(json.dumps(qwen_cfg, indent=4), encoding="utf-8")

    for fname in PHI4_FILES:
        download_file(f"{PHI4_BASE_URL}/{fname}", PHI4_DIR / fname, f"Phi-4-mini/{fname}")

    whisper_path = WHISPER_DIR / "ggml-base.bin"
    download_file(WHISPER_URL, whisper_path, "Whisper/ggml-base.bin")

    q_model, q_data = QWEN_DIR / "model.onnx", QWEN_DIR / "model.onnx.data"
    p_model, p_data = PHI4_DIR / "model.onnx", PHI4_DIR / "model.onnx.data"

    return [
        {
            "id": "qwen2.5-1.5b-int4-dml",
            "family": "local_llm",
            "version": "2.5.0",
            "precision": "INT4-DML",
            "file": "qwen2.5-1.5b-directml-int4/model.onnx",
            "directory": "qwen2.5-1.5b-directml-int4",
            "sha256": sha256_file(q_model),
            "weights_sha256": sha256_file(q_data),
            "size_bytes": q_model.stat().st_size + q_data.stat().st_size,
            "preferred_ep": "DirectML",
            "fallback_model_id": None,
            "slo_p95_latency_ms": 800.0,
            "slo_max_ram_mb": 2000.0,
            "metrics": {"context_length": 32768, "params_billions": 1.5, "tier": "fast"},
        },
        {
            "id": "phi-4-mini-int4-dml",
            "family": "local_llm",
            "version": "4.0.0",
            "precision": "INT4-RTN",
            "file": "phi-4-mini-directml-int4/model.onnx",
            "directory": "phi-4-mini-directml-int4",
            "sha256": sha256_file(p_model),
            "weights_sha256": sha256_file(p_data),
            "size_bytes": p_model.stat().st_size + p_data.stat().st_size,
            "preferred_ep": "DirectML",
            "fallback_model_id": "qwen2.5-1.5b-int4-dml",
            "slo_p95_latency_ms": 1500.0,
            "slo_max_ram_mb": 4200.0,
            "metrics": {"context_length": 131072, "params_billions": 3.8, "tier": "smart"},
        },
        {
            "id": "whisper-base-multilingual",
            "family": "speech_asr",
            "version": "1.0.0",
            "precision": "FP16/GGML",
            "file": "whisper/ggml-base.bin",
            "sha256": sha256_file(whisper_path),
            "size_bytes": whisper_path.stat().st_size,
            "preferred_ep": "CPU",
            "fallback_model_id": None,
            "slo_p95_latency_ms": 1200.0,
            "slo_max_ram_mb": 320.0,
            "metrics": {"languages": "multilingual (EN/JA+97)"},
        },
    ]


def main():
    from manifest_signing import save_manifest  # here, because CI imports this file as python.setup_models

    t0 = time.perf_counter()
    intent_entries, vocab = build_intent_router()
    ink_entries = build_ink_cnn()
    vad_entries = build_audio_vad()
    vision_entries = build_vision_resnet()
    foundation_entries = download_foundation_models()

    vocab_path = ONNX_DIR / "vocab.json"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    labels_path = ONNX_DIR / "labels.json"
    labels_path.write_text(
        json.dumps(
            {
                "intents": INTENT_LABELS,
                "sensitivities": SENSITIVITY_LABELS,
                "ink_gestures": INK_LABELS,
                "audio_classes": AUDIO_LABELS,
                "max_seq_len": MAX_SEQ_LEN,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    all_models = intent_entries + ink_entries + vad_entries + vision_entries + foundation_entries
    manifest = {
        "schema_version": "1.0.0",
        "catalog_version": "1.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "vocab_file": "onnx/vocab.json",
        "vocab_sha256": sha256_file(vocab_path),
        "labels_file": "onnx/labels.json",
        "labels_sha256": sha256_file(labels_path),
        "models": all_models,
    }
    manifest_path = save_manifest(MODELS_DIR, manifest)
    print(f"\nKairo model catalog ready ({len(all_models)} models) in {time.perf_counter()-t0:.1f}s -> {manifest_path}")


if __name__ == "__main__":
    main()
