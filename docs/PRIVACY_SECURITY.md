# Privacy & Security Architecture

Kairo is designed as a **local-first** Windows desktop utility. By default (`StrictLocalOnly = true`), **zero user data leaves the machine** — LLM generation, speech recognition, OCR, vision tagging, and ink gesture classification all execute on-device.

---

## 1. Data Boundary & Privacy Controls

1. **Zero Cloud Egress by Default:** Cloud escalation is disabled out of the box and requires both explicitly unchecking *Strict Local-Only* and providing a user-owned OpenAI-compatible endpoint/key (stored in process memory only, never persisted to disk).
2. **Pre-Routing PII & Confidentiality Shield (`PrivacyGuard`):**
   - Scans the prompt, clipboard, OCR text, voice transcript, custom instructions and earlier turns of the thread before any routing decision.
   - Detects and redacts: **US SSN**, **Luhn-validated card numbers**, **Japanese My Number** (check digit verified) and postal codes, **email addresses**, **phone numbers** (including Japanese numbers without hyphens and in full-width digits), **PEM private keys**, and **API keys and tokens** from OpenAI, Anthropic, GitHub, GitLab, Slack, Stripe, Google, AWS, Hugging Face and npm, plus JSON Web Tokens. English (`confidential`, `NDA`, `password`, `payroll`) and Japanese (`社外秘`, `個人情報`, `機密`, `パスワード`) markers also count as sensitive.
   - A local NER model then looks for names and places if the prompt would otherwise go to the cloud.
   - Any `SensitivePii` detection **hard-blocks cloud routing** even if cloud escalation is configured.
3. **Indexed documents stay local.** If a question matches your indexed documents, it is answered on-device, even with cloud escalation enabled. When `epzero_c.dll` is present, Kairo executes Epzero C++20 in-process via P/Invoke with zero network ports and zero Python subprocess; when falling back to the built-in SIMD store, chunks are encrypted at rest with Windows DPAPI (`rag_index_fallback.dat`).
4. **Privacy-Scrubbed Telemetry & Diagnostics:**
   - JSONL telemetry records only numeric latency, token counts, execution provider, hardware state, and sensitivity tier—**never** raw prompts, clipboard text, screenshots, or transcripts.
   - Diagnostic bundles (`kairo diagnose`) exclude all user content by construction.

---

## 2. STRIDE Threat Model Summary

| Threat | Vector | Mitigation in Kairo |
|---|---|---|
| **Information Disclosure** | User pastes credentials/PII and cloud escalation is enabled | `PrivacyGuard` hard-blocks cloud on `SensitivePii` and redacts PII patterns before any outbound call. |
| **Tampering (Model Supply Chain)** | Corrupted or poisoned `.onnx` / `.bin` model weights | Before any model is loaded, the manifest must carry a signature from the release key compiled into Kairo, or from a key you trusted on this PC (`kairo trust-key`), and the graph and weight files must match its SHA-256 hashes. Setup compares every third-party download with pinned hashes. |
| **Denial of Service (Memory Exhaustion)** | Multiple ONNX sessions + LLM exhaust laptop RAM | `HybridRouter` switches to low-footprint CPU INT8 below 2 GB free RAM; `KairoPipeServer` watchdog evicts idle LRU sessions below 1.8 GB. |
| **Spoofing / Cross-Process Abuse** | Unauthorized process connecting to local IPC | The named pipe (`\\.\pipe\Kairo.AI.v1`) admits only the Windows account that runs the daemon, and Kairo refuses to start without that restriction. Clients refuse a pipe owned by another account. There is no network port. |
| **Prompt Injection via OCR/Clipboard** | Malicious text inside a snipped webpage attempts to override behavior | OCR and clipboard payloads are clearly delimited as untrusted data blocks (`[Screen Snip OCR Text]`, `[Clipboard Context]`) and Kairo executes no shell/file tools automatically from LLM output. |

---

## 3. Known Limits

- **Pattern matching misses things.** `PrivacyGuard` recognises formats and keywords. It will not notice a secret without a recognisable shape, or sensitive facts written in ordinary words. Keep *Strict Local-Only* on if that matters.
- **The neural sensitivity classifier is weak.** It was trained on generated sentences and labels many harmless prompts private (see [EVALUATION.md](EVALUATION.md)). It can only make routing stricter, never unblock the cloud.
- **Other programs running as you are trusted.** They can connect to the pipe, read the document index, or add a trusted key. Native Epzero (`epzero_native_store`) and Python Epzero (`epzero_store`) WAL/snapshot files are stored unencrypted in `%LOCALAPPDATA%\Kairo` (protected by Windows user profile NTFS ACLs); when the built-in SIMD fallback store is active, `rag_index_fallback.dat` is encrypted with Windows DPAPI (`DataProtectionScope.CurrentUser`) and legacy plaintext `rag_index_fallback.json` files are automatically migrated and deleted after verified encrypted write.
- **History and fallback RAG storage are encrypted against other accounts only.** `history.dat` and `rag_index_fallback.dat` are protected with Windows DPAPI: another Windows account, or someone reading the disk, cannot open them, but any program running as you can. Kairo converts the readable `history.json` / `rag_index_fallback.json` of earlier versions at the first start and deletes them. Ordinary deletion does not wipe the old bytes from the disk.
- **Tokenizer and chat-template files are not hashed.** The model graph, its weights, the router vocabulary, and the file name in `genai_config.json` are checked.
- **`KAIRO_ALLOW_UNSIGNED_MODELS=1` turns off the signature check** (hashes are still compared). It exists for development.
