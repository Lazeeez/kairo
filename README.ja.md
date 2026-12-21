# Kairo — Windows向けオンデバイス・マルチモーダルAIコマンドバー (v4.0)

[English README](README.md) | [アーキテクチャ設計](docs/ARCHITECTURE.md) | [実測ベンチマーク](docs/BENCHMARKS.md) | [品質評価 (CIゲート)](docs/EVALUATION.md) | [プライバシー・セキュリティ](docs/PRIVACY_SECURITY.md) | [インタラクティブ・レポート (HTML)](docs/KAIRO_SHOWCASE_REPORT.html)

**Kairo** は、`Ctrl+Shift+Space` で瞬時に起動する **ローカルファースト・WindowsネイティブのマルチモーダルAIアシスタント** です。テキスト・音声（日英対応）・画面スニップ（OCR + VLM + CLIP）・手書きインク・ローカル文書/会議メモリを統合し、GPU（DirectML）・CPU・任意クラウドの間をハードウェア状態とプライバシー境界に応じて決定論的にルーティングします。

> **設計哲学:** クラウド前提のラッパーではなく、**「6GB VRAM 搭載ノートPC上で毎日快適に動作し、プライバシーを守り、他アプリやゲームとVRAMを協調共有する次世代AI PCランタイム」** として設計・実装しています。

---

## 主な機能（v4.0）

- **デュアルSLM・ハードウェア適応ルーティング（ONNX Runtime GenAI + DirectML）**
  - **Fast層:** `Qwen2.5-1.5B-Instruct`（INT4 / 1.34 GB）— RTX 4050 DirectML上で **最大 106.1 tok/s**（CPU比 **12〜19倍高速**）、サンドボックスPython `pass@1` **100%**。
  - **Smart層:** `Phi-4-mini-instruct`（3.8B INT4 / 3.41 GB）— **48.7〜57.4 tok/s**、自然な日本語敬語（EN↔JA）と複雑なコード・設計推論を担当。
  - **永続マルチターン KV-Cache:** スレッド単位で `Generator` の KV-Cache を保持し、2ターン目以降は差分トークンのみを追加処理。
- **Epzero C++20 ハイブリッドベクトルDB + ローカルRAG**
  - 自作 C++20 ベクトルエンジン **[Epzero](https://epzero.dev) (`v1.4.0`)** をローカル stdio JSON-RPC ブリッジ経由で統合（ポート開放ゼロ・ネットワーク露出ゼロ）。
  - **AVX2 SIMD HNSW + BM25 全文検索（RRFハイブリッド融合）+ 耐障害 CRC32C WAL** により、Multilingual E5-Small（384次元・日英対応）で PDF・コード・Markdown・会議議事録を高速検索。
  - SHA-256 差分インデクシング、`FileSystemWatcher` によるフォルダ自動再インデックス、専用 **Knowledge Base Manager UI** を実装。
- **完全ローカル・ミーティングコパイロット（クラウドボット不要）**
  - `NAudio.Wasapi` による **デュアルチャネル録音**（システム音声 `[Meeting]` とマイク `[You]` を分離）＋ 発話休止エンドポインティング ＋ **Silero VAD v5** ＋ **Whisper Base（日英自動判定）**。
  - 議事録をワンクリックで **Epzero** に保存し、後からハイブリッド検索可能。
- **ゲーム・他アプリ協調型 アイドルVRAM自動解放（AI PC向け最適化）**
  - Win32 `SHQueryUserNotificationState` によるフルスクリーン／Direct3Dゲーム検知、DXGI リアルタイム空きVRAM監視（`IDXGIAdapter3::QueryVideoMemoryInfo`）、NVIDIA NVML GPU温度/消費電力監視（82°C/88°C サーマルヒステリシス）。
  - フルスクリーンアプリ起動時・VRAM逼迫時・5分アイドル時に GPU 上の SLM セッションを自動解放し、ETW イベントを出力。
- **多層プライバシー保護（日本固有の機密情報にも対応）**
  - 正規表現（日本の**マイナンバー12桁チェックディジット検証**・郵便番号 `〒`・SSN・クレジットカード Luhn・APIキー・日英社外秘キーワード）＋ ローカル **mBERT 多言語NER ONNX** による非構造化個人情報（人名・地名）検知 ＋ プロンプトインジェクション検知。
  - 機密データ検知時はクラウド送信をハードブロックし、完全ローカル推論に固定。
- **セキュリティ・運用性・プロファイリング**
  - 17個のオンデバイスモデルを **ECDSA P-256 デジタル署名 + SHA-256** で起動時検証（アトミック・ロールバック対応）。
  - Windows バックグラウンドサービス（`Kairo.Daemon`）とユーザーSID ACL保護付き Named Pipe（`\\.\pipe\Kairo.AI.v1`）。
  - ネイティブ Windows ETW プロバイダ（`Kairo-OnDeviceAI-Runtime`）および **Windows Performance Recorder プロファイル（`packaging/Kairo.wprp`）** を同梱し、WPA で GPU/CPU トレースと相関分析可能。

---

## 実測パフォーマンス（実機: Intel Core i5-13420H + RTX 4050 Laptop 6GB）

| コンポーネント | 実行バックエンド | 実測値 |
|---|---|---|
| **Qwen2.5-1.5B (INT4)** | DirectML GPU (Graph Capture) | **95.9 – 106.1 tok/s** · TTFT ~150 ms（CPU比 12–19×） |
| **Phi-4-mini 3.8B (INT4)** | DirectML GPU (Graph Capture) | **48.7 – 57.4 tok/s** · EN↔JA 敬語品質 +20% |
| **軽量 ONNX 分類器 (<2 MB)** | CPU Execution Provider | **P95 0.41 ms**（DirectML 1.76 ms より 4–6× 高速 → CPU優先配置） |
| **Silero VAD v5 / CLIP ViT-B/32 / mBERT NER / ViT-GPT2 VLM** | ONNX Runtime (QUInt8) | 100% ローカル実行・6 GB VRAM予算内に収束 |
| **Epzero C++20 HNSW + BM25** | AVX2 SIMD + CRC32C WAL | 詳細実測は [docs/BENCHMARKS.md](docs/BENCHMARKS.md) および [HTMLレポート](docs/KAIRO_SHOWCASE_REPORT.html) を参照 |

### 設計上の重要な実測知見（ADRに記録）
1. **ONNX `If` 制御フローと DirectML Graph Capture:** `Phi-3.5-mini` (LongRoPE) のグラフ内 `If` ノードが `onnxruntime-genai` の DirectML Graph Capture を阻害し CPU 3.3 tok/s にフォールバックする事象を特定。制御フローノードを含まない `Qwen2.5-1.5B` / `Phi-4-mini` 構成により 100+ tok/s を達成（[docs/EVALUATION.md](docs/EVALUATION.md)）。
2. **CPU vs GPU ワークロード境界:** 2 MB 未満の小型分類器は PCIe 転送・DirectML ディスパッチのオーバーヘッドにより CPU の方が 4〜6 倍高速であることを実測し、モデルサイズ別の最適 EP 配置を自動化（[ADR-002](docs/adr/ADR-002-onnx-directml-abstraction.md)）。
3. **6 GB VRAM 制約下でのマルチモーダル設計 & Epzero C++20統合:** 5.1 GB 超の単一 VLM ではなく、`Windows.Media.Ocr` + `CLIP ViT-B/32 (88 MB)` + `ViT-GPT2 (244 MB)` + 排他的ロード制御の Dual-SLM + Epzero C++20 WAL + ゲーム協調型アイドルVRAM自動解放により、6 GB GPU環境でも安定した応答性を実現（[ADR-006](docs/adr/006-epzero-vector-store-and-idle-vram.md)）。

---

## クイックスタート

```powershell
# 1. Kairo デーモン + WPF コマンドバーを起動
.\Launch-Kairo.ps1

# 2. CLI によるハードウェア・署名・Epzero RAG 検証
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\Kairo.Cli.exe probe
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\Kairo.Cli.exe verify
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\Kairo.Cli.exe rag-health
```

---

## ライセンス
MIT License
