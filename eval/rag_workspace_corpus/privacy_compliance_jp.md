# APPI (個人情報保護法) & SOC2 Local Privacy Compliance Checklist

This checklist governs Kairo deployments in Japanese and international enterprise environments.

## Data Residency & Telemetry Controls

- **Zero Default Cloud Egress**: `UserSettings.StrictLocalOnly` defaults to `true`. Cloud API keys exist strictly in process memory (`RoutingOptions.CloudApiKey`) and are never serialized to `settings.json` or `history.dat`.
- **HTTPS Transport Enforcement**: `CloudLlmClient.ValidateEndpointUri` rejects plaintext `http://` endpoints except loopback hosts (`localhost`, `127.0.0.1`, `[::1]`) for local Ollama/vLLM bridges.
- **Privacy-Scrubbed Diagnostics (`kairo diagnose`)**: Diagnostic zip archives contain hardware profiles, model SHA-256 verification status, and numeric latency histograms only — never raw prompts, OCR snippets, or meeting transcripts.
- **APPI 個人情報保護法対応**: マイナンバー・氏名・住所・電話番号・メールアドレスは端末内の正規表現およびローカルmBERT NERモデルで検知し、社外クラウドへ一切送信しない設計とする。
