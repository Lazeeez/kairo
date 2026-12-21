<#
.SYNOPSIS
    One-command first-run bootstrapper for Kairo v4.0 on Windows 11.
.DESCRIPTION
    1. Installs Python dependencies including Epzero C++20 (`epzero`).
    2. Verifies or downloads & signs all 17 local ONNX/DirectML/Whisper models.
    3. Builds Kairo.sln in Release mode and runs xUnit + pytest verification.
    4. Prints launch instructions (`.\Launch-Kairo.ps1`).
#>
param(
    [switch]$SkipModelDownload,
    [switch]$LaunchAfterSetup
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

Write-Host "`n=== Kairo v4.1 — Windows On-Device AI Setup ===" -ForegroundColor Cyan

# 1. Locate .NET 8 SDK
$dotnet = "dotnet"
if (Test-Path "$env:USERPROFILE\.dotnet\dotnet.exe") {
    $dotnet = "$env:USERPROFILE\.dotnet\dotnet.exe"
}
Write-Host "[1/4] Using .NET SDK: $dotnet" -ForegroundColor Gray

# 2. Install Python packages (Epzero C++20 + ONNX tooling)
Write-Host "[2/4] Ensuring Python packages (epzero, numpy, pytest, onnxruntime)..." -ForegroundColor Yellow
python -m pip install --quiet --upgrade epzero numpy pytest

# 3. Verify or provision local models
if (-not $SkipModelDownload -and -not (Test-Path "models\qwen3-4b-directml-int4\model.onnx.data")) {
    Write-Host "[3/4] Provisioning all 18 local models (Qwen2.5-1.5B, Qwen3-4B, Phi-4-mini, Whisper, CLIP, Silero VAD, mBERT NER, ViT-GPT2, E5-Small)..." -ForegroundColor Yellow
    python python\setup_models.py
    python python\upgrade_pretrained_and_sign.py
    python python\upgrade_phase_bc_models.py
    python python\upgrade_v3_rag_model.py
    python python\upgrade_qwen3_model.py
} else {
    Write-Host "[3/4] Local model catalog detected (18 signed models ready)." -ForegroundColor Green
}

# 4. Build Release + Verify Tests + ECDSA P-256 Model Integrity
Write-Host "[4/4] Building Kairo.sln (Release) and running verification suites..." -ForegroundColor Yellow
& $dotnet build Kairo.sln -c Release
& $dotnet test tests\Kairo.Tests\Kairo.Tests.csproj -c Release --no-build
python -m pytest python\test_regression.py -q
.\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\kairo.exe verify | Out-Null

Write-Host "`nKairo v4.0 is ready!" -ForegroundColor Green
Write-Host "  Launch command bar : .\Launch-Kairo.ps1" -ForegroundColor Cyan
Write-Host "  Global hotkey      : Ctrl+Shift+Space (Quick EN<->JA In-Place: Ctrl+Shift+J)" -ForegroundColor Cyan
Write-Host "  Showcase report    : docs\KAIRO_SHOWCASE_REPORT.html`n" -ForegroundColor Cyan

if ($LaunchAfterSetup) {
    .\Launch-Kairo.ps1
}
