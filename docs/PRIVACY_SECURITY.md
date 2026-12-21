# Privacy & Security Architecture

Kairo is designed as a **local-first** Windows desktop utility. By default (`StrictLocalOnly = true`), **zero user data leaves the machine** — LLM generation, speech recognition, OCR, vision tagging, and ink gesture classification all execute on-device.

---

## 1. Data Boundary & Privacy Controls

1. **Zero Cloud Egress by Default:** Cloud escalation is disabled out of the box and requires both explicitly unchecking *Strict Local-Only* and providing a user-owned OpenAI-compatible endpoint/key (stored in process memory only, never persisted to disk).
2. **Pre-Routing PII & Confidentiality Shield (`PrivacyGuard`):**
   - Scans fused inputs (typed prompt + clipboard + OCR + voice transcript) before any routing decision.
   - Detects and redacts: **US SSN**, **Luhn-validated Credit Card numbers**, **API Keys / Bearer tokens** (`sk-...`, `ghp_...`, `AIza...`), **Email addresses**, **Phone numbers**, **PEM Private Key headers**, plus English (`confidential`, `NDA`, `password`, `payroll`) and Japanese (`社外秘`, `個人情報`, `機密`, `パスワード`) sensitivity markers.
   - Any `SensitivePii` detection **hard-blocks cloud routing** even if cloud escalation is configured.
3. **Privacy-Scrubbed Telemetry & Diagnostics:**
   - JSONL telemetry records only numeric latency, token counts, execution provider, hardware state, and sensitivity tier—**never** raw prompts, clipboard text, screenshots, or transcripts.
   - Diagnostic bundles (`kairo diagnose`) exclude all user content by construction.

---

## 2. STRIDE Threat Model Summary

| Threat | Vector | Mitigation in Kairo |
|---|---|---|
| **Information Disclosure** | User pastes credentials/PII and cloud escalation is enabled | `PrivacyGuard` hard-blocks cloud on `SensitivePii` and redacts PII patterns before any outbound call. |
| **Tampering (Model Supply Chain)** | Corrupted or poisoned `.onnx` / `.bin` model weights | `models/manifest.json` pins SHA-256 digests; `ModelCatalog.VerifyAll()` and `kairo verify` detect mismatches before load. |
| **Denial of Service (Memory Exhaustion)** | Multiple ONNX sessions + LLM exhaust laptop RAM | `HybridRouter` switches to low-footprint CPU INT8 below 2 GB free RAM; `KairoPipeServer` watchdog evicts idle LRU sessions below 1.8 GB. |
| **Spoofing / Cross-Process Abuse** | Unauthorized process connecting to local IPC | Local Named Pipe (`\\.\pipe\Kairo.AI.v1`) avoids network/TCP exposure; no inbound firewall ports are opened. |
| **Prompt Injection via OCR/Clipboard** | Malicious text inside a snipped webpage attempts to override behavior | OCR and clipboard payloads are clearly delimited as untrusted data blocks (`[Screen Snip OCR Text]`, `[Clipboard Context]`) and Kairo executes no shell/file tools automatically from LLM output. |
