# ADR-005: Model Catalog Versioning, SHA-256 Integrity & Post-Release Diagnostics

## Status
Accepted

## Context
Shipping ML models alongside client software creates supply-chain and field-support challenges: corrupted downloads, mismatched tokenizer/model versions, driver regressions after Windows updates, and hard-to-reproduce user bug reports.

## Decision
1. **Versioned Manifest (`models/manifest.json`):** Every model artifact declares its semantic `version`, `precision`, `preferred_ep`, `fallback_model_id`, `slo_p95_latency_ms`, `slo_max_ram_mb`, and `sha256` digest.
2. **Integrity Verification (`kairo verify`):** `ModelCatalog.VerifyAll()` validates artifact existence and SHA-256 checksums before release or on demand, rejecting tampered or partial files cleanly.
3. **Privacy-Scrubbed Diagnostic Bundle (`kairo diagnose` / UI button):** Exports a `.zip` containing only hardware specs, DXGI GPU info, model verification status, and numeric latency/routing telemetry—strictly excluding prompts, clipboard text, screenshots, and voice transcripts.

## Trade-offs
- **Pros:** Reproducible model/code pairing, fast triage of GPU driver or RAM-pressure issues after deployment, zero PII leakage in support tickets.
- **Cons:** Updating any model requires regenerating `manifest.json` via `python/setup_models.py` and re-running the regression suite.
