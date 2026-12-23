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
- **Cons:** Updating any model requires regenerating the catalog via `python/setup_models.py` and re-running the regression suite.

## Amendment (December 2026)
Verification used to run only on demand, and the public key was read from the same folder as the models, so replacing the folder defeated it. Now every model is checked before it is loaded, the release key is compiled into Kairo, and catalogs built on your own PC need a one-time `kairo trust-key`. The signature covers the manifest with CRLF line endings, so it also verifies on checkouts that use LF.

Setup used to train the four small helper models on every PC. The files change with the PyTorch version, so their hashes often differed from the published ones, and each PC needed PyTorch and its own signing key, and the tracked `manifest.json` and `manifest.sig` were overwritten. `python/install_models.py` now downloads the original helper models from the v4.1.1 release and the other models at fixed revisions, and checks each one against the published catalog.

Training them is still possible with `Setup-Kairo.ps1 -TrainHelperModels`. This writes `models/manifest.local.json` and `models/manifest.local.sig`, which Git ignores. Kairo uses them instead of the published pair when they exist, under the same signature and hash checks.
