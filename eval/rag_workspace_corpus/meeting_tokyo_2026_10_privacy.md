# 東京セキュリティ定例議事録（2026年10月18日）

- **参加者**: 佐藤健司（セキュリティ担当）、高橋美咲（Windowsクライアント）、田中大輔（QA）
- **議題**: エンタープライズ導入に向けた個人情報保護とローカルストレージ暗号化

## 決定事項

1. **マイナンバーおよび社外秘データの厳格なクラウド遮断**:
   - 日本の12桁マイナンバーはチェックディジット検証（`IsValidJpMyNumber`）を行い、誤検知を抑えつつ確実に `[REDACTED_JP_MYNUMBER]` へマスクする。
   - 「社外秘」「個人情報」「機密」「パスワード」などの日本語マーカーが含まれるプロンプトやクリップボードは、`StrictLocalOnly` がオフであってもクラウド送信を強制ブロックする。
2. **フォールバックRAGインデックスのDPAPI暗号化**:
   - Epzeroが利用できない環境で使われる `InMemorySimdVectorStore` は、平文 `rag_index_fallback.json` を廃止し、Windows DPAPI（`DataProtectionScope.CurrentUser`）で暗号化した `rag_index_fallback.dat` へ保存する。
   - 既存ユーザーの `rag_index_fallback.json` は初回起動時に一方向マイグレーションし、暗号化書き込みと復号検証が成功した後にのみ平文ファイルを削除する。
3. **破損ファイルの保全**:
   - 復号失敗（別Windowsアカウントからのコピー等）やJSON破損が発生した場合は、上書きせず `.corrupt-*` として退避する。
