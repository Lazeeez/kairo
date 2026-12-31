# Kairo v4.2 Release Readiness Checklist

Before tagging a production release, every engineer must verify the following automated gates:

1. **Zero-Warning .NET Release Build**:
   Run `dotnet build -c Release --no-restore -m:1 /nodeReuse:false` and verify **0 warnings, 0 errors** across all 7 solution projects.
2. **Native C++20 Epzero Build (`scripts/Build-NativeEpzero.ps1`)**:
   Compile `epzero_c.dll` from the sibling `Epzero/engine` repository with `-DEPZERO_BUILD_C_API=ON` and copy it into Kairo's Release output folders.
3. **Dual-Mode xUnit Verification**:
   Run `Kairo.Tests.dll` both with `KAIRO_EPZERO_DLL` pointing to `epzero_c.dll` (verifying Tier-1 native P/Invoke WAL persistence and normalized cosine) and with `KAIRO_EPZERO_DLL` unset (verifying clean fallback to Python Epzero and DPAPI SIMD store).
4. **Python & Bilingual RAG Evaluation**:
   Run `pytest` across `test_epzero_worker.py`, `test_install_models.py`, `test_manifest_signing.py`, and `test_regression.py`, then execute `python python/eval_rag_workspace.py` to refresh `eval/results/rag_workspace_eval.json`.
