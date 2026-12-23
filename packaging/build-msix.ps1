<#
.SYNOPSIS
    Publishes a self-contained Kairo x64 release bundle and prepares an MSIX staging folder
    ready for makeappx.exe & signtool.exe Authenticode signing.
#>
param(
    [string]$OutDir = (Join-Path $PSScriptRoot "..\publish\msix-staging")
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$dotnet = if (Test-Path "$env:USERPROFILE\.dotnet\dotnet.exe") { "$env:USERPROFILE\.dotnet\dotnet.exe" } else { "dotnet" }

Write-Host "Publishing Kairo.App and Kairo.Daemon (Release, win-x64)..."
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
& $dotnet publish (Join-Path $root "src\Kairo.App\Kairo.App.csproj") -c Release -r win-x64 --self-contained false -o $OutDir
if ($LASTEXITCODE -ne 0) { throw "Publishing Kairo.App failed." }
& $dotnet publish (Join-Path $root "src\Kairo.Daemon\Kairo.Daemon.csproj") -c Release -r win-x64 --self-contained false -o (Join-Path $OutDir "daemon")
if ($LASTEXITCODE -ne 0) { throw "Publishing Kairo.Daemon failed." }
Copy-Item (Join-Path $PSScriptRoot "Package.appxmanifest") -Destination (Join-Path $OutDir "AppxManifest.xml") -Force
# Kairo looks for models\manifest.json next to, or above, its executable. The weights are not packaged.
$modelsOut = Join-Path $OutDir "models"
New-Item -ItemType Directory -Force -Path (Join-Path $modelsOut "onnx") | Out-Null
foreach ($file in "manifest.json", "manifest.sig", "manifest_pubkey.pem", "onnx\labels.json", "onnx\vocab.json") {
    Copy-Item (Join-Path $root "models\$file") -Destination (Join-Path $modelsOut $file) -Force
}

Write-Host "MSIX staging ready at $OutDir"
Write-Host "To seal & sign on a machine with Windows SDK:"
Write-Host "  makeappx pack /d `"$OutDir`" /p Kairo_2.0.0.0_x64.msix"
Write-Host "  signtool sign /fd SHA256 /f <cert.pfx> /p <pwd> Kairo_2.0.0.0_x64.msix"
