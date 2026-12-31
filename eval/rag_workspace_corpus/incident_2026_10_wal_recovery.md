# Incident Postmortem: INC-2026-1022 — Torn WAL Tail After Sudden Laptop Sleep

- **Date**: 2026-10-22
- **Severity**: SEV-3 (Zero data loss; automatic recovery verified)
- **Component**: `epzero_c.dll` (`epzero_store_open` / `c_docs.wal` + `c_docs.snap`)

## Summary

During a 4,000-chunk workspace reindex, a test laptop entered forced battery hibernation mid-write, leaving an incomplete final record at the tail of `c_docs.wal`.

## Why Recovery Succeeded Without Data Loss

1. Every WAL frame in `c_docs.wal` and `epzero.wal` carries a reflected Castagnoli **CRC32C** checksum over its payload.
2. On reopen, `open_and_replay_docs_wal()` verified frames sequentially, detected the CRC32C mismatch on the torn final record, truncated the tail at the last valid frame boundary, and called `_commit(fd)` (`fsync`).
3. `reconcile_with_db_and_rebuild_text()` removed any orphaned metadata rows missing from `db->contains(label)` and rebuilt the Okapi BM25 `TextIndex` in memory.
4. Running `epzero_store_compact()` wrote a fresh atomic `c_docs.snap` (via `c_docs.snap.tmp` + `rename`) and truncated `c_docs.wal` back to 0 bytes.
