"""Checks the small trained intent classifier on hand-written prompts it was not generated from.

The accuracy stored in models/manifest.json comes from the same sentence templates the router was
trained on, so it says little about real use. This small set (5 prompts per intent, written without
looking at model output) is a sanity check, not a benchmark. Kairo now uses this model's intent only when the example-based
router cannot run; `kairo eval-intents` compares the two.

Run: python python/eval_router_handwritten.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).resolve().parents[1] / "models"

PROMPTS = json.loads((MODELS.parent / "eval" / "intent_prompts.json").read_text(encoding="utf-8"))["first"]


def main() -> None:
    manifest = json.loads((MODELS / "manifest.json").read_text(encoding="utf-8"))
    vocab = json.loads((MODELS / manifest["vocab_file"]).read_text(encoding="utf-8"))
    labels = json.loads((MODELS / manifest["labels_file"]).read_text(encoding="utf-8"))
    session = ort.InferenceSession(str(MODELS / "onnx" / "intent_router_int8.onnx"), providers=["CPUExecutionProvider"])

    correct = public = total = known = words = 0
    top_complexity = 0.0
    for intent, prompts in PROMPTS.items():
        for prompt in prompts:
            tokens = re.findall(r"[a-z0-9_@#\$%\.-]+|[\u3040-\u30ff\u4e00-\u9fff]+", prompt.lower())[: labels["max_seq_len"]]
            ids = np.zeros((1, labels["max_seq_len"]), dtype=np.int64)
            ids[0, : len(tokens)] = [vocab.get(t, 1) for t in tokens]
            intent_logits, sensitivity_logits, complexity = session.run(None, {"input_ids": ids})
            total += 1
            words += len(tokens)
            known += sum(t in vocab for t in tokens)
            correct += labels["intents"][int(intent_logits.argmax())] == intent
            public += labels["sensitivities"][int(sensitivity_logits.argmax())] == "public"
            top_complexity = max(top_complexity, float(complexity.reshape(-1)[0]))
    print(json.dumps({
        "prompts": total,
        "intent_accuracy": round(correct / total, 3),
        "labelled_public": round(public / total, 3),  # every prompt here is public
        "highest_complexity": round(top_complexity, 3),
        "words_in_vocabulary": round(known / words, 3),
        "vocabulary_size": len(vocab),
    }, indent=2))


if __name__ == "__main__":
    main()
