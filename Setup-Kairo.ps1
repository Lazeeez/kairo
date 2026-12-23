<#
.SYNOPSIS
    One-command first-run bootstrapper for Kairo v4.1 on Windows 11.
.DESCRIPTION
    1. Installs Python dependencies including Epzero C++20 (`epzero`).
    2. Downloads every model and checks it against the published, signed catalog.
    3. Builds Kairo.sln in Release mode and runs xUnit + pytest verification.
    4. Prints launch instructions (`.\Launch-Kairo.ps1`).
.PARAMETER SkipModelDownload
    Leaves the models folder alone and skips the checks that need it.
.PARAMETER TrainHelperModels
    Trains the four small helper models on this PC instead of downloading them. This installs PyTorch and
    signs a model list of your own (models\manifest.local.json) with a key created on this PC.
#>
param(
    [switch]$SkipModelDownload,
    [switch]$TrainHelperModels,
    [switch]$LaunchAfterSetup
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

# PowerShell does not stop when a program fails, so check every exit code.
function Invoke-Step([string]$Name, [scriptblock]$Command) {
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit code $LASTEXITCODE)." }
}

Write-Host "`n=== Kairo v4.1 — Windows On-Device AI Setup ===" -ForegroundColor Cyan

# 1. Locate .NET 8 SDK
$dotnet = "dotnet"
if (Test-Path "$env:USERPROFILE\.dotnet\dotnet.exe") {
    $dotnet = "$env:USERPROFILE\.dotnet\dotnet.exe"
}
Write-Host "[1/4] Using .NET SDK: $dotnet" -ForegroundColor Gray

# 2. Install Python packages (Epzero C++20 + ONNX Runtime)
Write-Host "[2/4] Ensuring Python packages (epzero, numpy, pytest, onnxruntime)..." -ForegroundColor Yellow
Invoke-Step "Installing Python packages" { python -m pip install --quiet --upgrade epzero numpy pytest requests cryptography onnxruntime }

# 3. Verify or provision local models
if ($SkipModelDownload) {
    Write-Host "[3/4] Skipping model download." -ForegroundColor Green
} elseif ($TrainHelperModels) {
    Write-Host "[3/4] Training the helper models and downloading the others..." -ForegroundColor Yellow
    Invoke-Step "Installing PyTorch (used to train the helper models)" { python -m pip install --quiet torch torchvision onnx onnxscript }
    foreach ($script in "setup_models", "upgrade_pretrained_and_sign", "upgrade_phase_bc_models", "upgrade_v3_rag_model", "upgrade_qwen3_model") {
        Invoke-Step "python\$script.py" { python "python\$script.py" }
    }
} else {
    Write-Host "[3/4] Downloading the models (about 9 GB) and checking them. Files that are already here are kept..." -ForegroundColor Yellow
    Invoke-Step "Installing the models" { python python\install_models.py }
}

# 4. Build Release + Verify Tests + ECDSA P-256 Model Integrity
Write-Host "[4/4] Building Kairo.sln (Release) and running verification suites..." -ForegroundColor Yellow
Invoke-Step "Building Kairo.sln" { & $dotnet build Kairo.sln -c Release }
$kairo = ".\src\Kairo.Cli\bin\Release\net8.0-windows10.0.19041.0\kairo.exe"
if (Test-Path "models\manifest_pubkey.local.pem") {
    Write-Host "      This PC has its own model key. Trusting it for this Windows account." -ForegroundColor Gray
    Invoke-Step "Trusting the local model key" { & $kairo trust-key models\manifest_pubkey.local.pem }
}
Invoke-Step "C# tests" { & $dotnet test tests\Kairo.Tests\Kairo.Tests.csproj -c Release --no-build }
Invoke-Step "Knowledge base tests" { python -m pytest python\test_epzero_worker.py -q }
if ($SkipModelDownload) {
    Write-Host "      Model checks skipped (-SkipModelDownload)." -ForegroundColor Gray
} else {
    Invoke-Step "Model regression tests" { python -m pytest python\test_regression.py -q }
    Invoke-Step "Model verification" { & $kairo verify --full | Out-Null }
}

Write-Host "`nKairo v4.1 is ready!" -ForegroundColor Green
Write-Host "  Launch command bar : .\Launch-Kairo.ps1" -ForegroundColor Cyan
Write-Host "  Global hotkey      : Ctrl+Shift+Space (Quick EN<->JA In-Place: Ctrl+Shift+J)" -ForegroundColor Cyan
Write-Host "  Showcase report    : docs\KAIRO_SHOWCASE_REPORT.html`n" -ForegroundColor Cyan

if ($LaunchAfterSetup) {
    .\Launch-Kairo.ps1
}
