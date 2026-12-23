<#
.SYNOPSIS
    Launches Kairo cleanly for daily use: starts Kairo.Daemon in background (if not already running)
    and opens the Kairo floating command bar (Ctrl+Shift+Space).
#>
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$daemonExe = Join-Path $root "src\Kairo.Daemon\bin\Release\net8.0-windows10.0.19041.0\Kairo.Daemon.exe"
$appExe    = Join-Path $root "src\Kairo.App\bin\Release\net8.0-windows10.0.19041.0\Kairo.App.exe"

if (-not (Test-Path $appExe)) {
    Write-Host "Building Kairo in Release mode first..."
    $dotnet = if (Test-Path "$env:USERPROFILE\.dotnet\dotnet.exe") { "$env:USERPROFILE\.dotnet\dotnet.exe" } else { "dotnet" }
    & $dotnet build (Join-Path $root "Kairo.sln") -c Release
}

# The models are too large for git, so a fresh copy has only the list of them.
$models = Join-Path $root "models"
$catalog = Join-Path $models "manifest.local.json"   # written by setup on this PC
if (-not (Test-Path $catalog)) { $catalog = Join-Path $models "manifest.json" }
$missing = @((Get-Content $catalog -Raw | ConvertFrom-Json).models |
    Where-Object { -not (Test-Path (Join-Path $models $_.file)) })
if ($missing.Count -gt 0) {
    Write-Host "$($missing.Count) model files are missing, so Kairo cannot answer yet. Run .\Setup-Kairo.ps1 first." -ForegroundColor Yellow
    exit 1
}

$runningDaemon = Get-Process -Name "Kairo.Daemon" -ErrorAction SilentlyContinue
if (-not $runningDaemon -and (Test-Path $daemonExe)) {
    Write-Host "Starting Kairo.Daemon (warm ONNX DirectML background service)..."
    Start-Process -FilePath $daemonExe -WorkingDirectory $root -WindowStyle Hidden
    Start-Sleep -Milliseconds 700
}

Write-Host "Launching Kairo Command Bar (Global Hotkey: Ctrl+Shift+Space)..."
Start-Process -FilePath $appExe -WorkingDirectory $root
