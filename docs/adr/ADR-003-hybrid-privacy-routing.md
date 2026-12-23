# ADR-003: Privacy-First Hybrid Local/Cloud Routing Policy

## Status
Accepted

## Context
Users frequently paste stack traces, internal emails, API keys, or screenshots of confidential documents into a desktop assistant. Sending all prompts unconditionally to a cloud LLM violates privacy and fails offline; conversely, never allowing cloud escalation limits optional reasoning on complex public questions when a user explicitly configures an API key.

## Decision
Implement a deterministic, two-stage policy boundary (`PrivacyGuard` + `HybridRouter`):
1. **Strict Local-Only Default:** Out of the box, Kairo makes **zero outbound network requests**. Everything (LLM, Whisper ASR, Windows OCR, Vision, Ink, Intent) executes locally.
2. **Pre-Routing Privacy Scan:** Every fused prompt (typed text + clipboard + OCR + voice transcript) is scanned by regex/Luhn PII detectors (SSN, credit card, API keys/tokens, email, phone, private key headers, English & Japanese confidentiality markers) combined with a local ONNX sensitivity classifier (`intent-router-int8`).
3. **Hard Boundary & Explainable Receipts:** Any `SensitivePii` classification hard-blocks cloud escalation even if the user enabled a cloud key, and every response carries an auditable `RoutingReceipt` explaining *why* a target was chosen (`DirectML GPU`, `CPU INT8`, or `Cloud`).
4. **Hardware-Aware Power & Memory Adaptation:** When on battery <=20% (or Battery Saver ON) or available RAM <2 GB, Kairo switches to compact CPU INT8 execution and triggers LRU session eviction instead of waking the discrete GPU.

## Trade-offs
- **Pros:** Zero accidental data leakage, transparent explainability for debugging, graceful offline and battery-constrained behavior.
- **Cons:** Regex + compact neural classifier can occasionally produce conservative false positives (forcing local execution when cloud was safe), which is acceptable because local Phi-3.5-mini remains high-quality.

> **Note:** This record names the Phi-3 model used at the time. Kairo now ships Qwen2.5-1.5B, Qwen3-4B and Phi-4-mini. The decision itself still stands.
