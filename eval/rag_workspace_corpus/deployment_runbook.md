# Kairo Production Deployment & Rollback Runbook

## 1. Pre-Release Signing Gate

Every published model catalog (`models/manifest.json`) MUST be signed offline with the hardware-backed ECDSA P-256 release key:

```powershell
python python\manifest_signing.py sign models\manifest.json models\manifest.sig
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\kairo.exe verify --full
```

If `manifest.sig` does not match the pinned public key compiled into `ModelTrust.ReleasePublicKeyPem`, `ModelCatalog` refuses to load any ONNX session unless a developer explicitly enables `KAIRO_ALLOW_UNSIGNED_MODELS=1`.

## 2. Canary Ring Promotion (MSIX / winget)

- **Ring 0 (Internal Dogfood, 5%)**: Soak 24 hours; abort if crash-free session rate < 99.7% or DirectML fallback rate > 4%.
- **Ring 1 (Early Adopters, 25%)**: Monitor P95 TTFT on 6 GB RTX 4050 laptops (< 220 ms for Qwen2.5-1.5B).
- **Ring 2 (General Availability, 100%)**: Publish MSIX bundle and winget manifest PR.

## 3. Emergency Manifest Rollback

If a staged catalog update introduces a corrupted graph or hash mismatch, execute atomic rollback immediately:

```powershell
kairo rollback-manifest
```

This restores the previous `manifest.json` and matching `manifest.sig` pair from the staging backup without requiring network access.
