<#
.SYNOPSIS
    Publishes a framework-dependent Kairo x64 release bundle and prepares an MSIX staging folder
    ready for makeappx.exe & signtool.exe Authenticode signing.
#>
param(
    [string]$OutDir = (Join-Path $PSScriptRoot "..\publish\msix-staging"),
    [string]$EpzeroDllPath = "",
    [switch]$AllowFallbackOnly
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
& $dotnet publish (Join-Path $root "src\Kairo.Cli\Kairo.Cli.csproj") -c Release -r win-x64 --self-contained false -o (Join-Path $OutDir "cli")
if ($LASTEXITCODE -ne 0) { throw "Publishing Kairo.Cli failed." }

# Bundle native epzero_c.dll when available (zero-Python Tier-1 in-process C++20 HNSW+BM25+WAL RAG)
$resolvedDll = $EpzeroDllPath
if (-not $resolvedDll -and $env:KAIRO_EPZERO_DLL -and (Test-Path $env:KAIRO_EPZERO_DLL)) {
    $resolvedDll = $env:KAIRO_EPZERO_DLL
}
if (-not $resolvedDll) {
    $candidate = Join-Path $root "src\Kairo.App\bin\Release\net8.0-windows10.0.19041.0\epzero_c.dll"
    if (Test-Path $candidate) { $resolvedDll = $candidate }
}
if (-not $resolvedDll) {
    $siblingEpzero = Join-Path (Split-Path $root -Parent) "Epzero\engine\include\epzero\epzero_c.h"
    $buildScript = Join-Path $root "scripts\Build-NativeEpzero.ps1"
    if ((Test-Path $siblingEpzero) -and (Test-Path $buildScript)) {
        Write-Host "Building native epzero_c.dll from sibling Epzero repository..."
        & $buildScript -SkipCopy
        $tempDll = Join-Path $env:TEMP "epzero-win-build\epzero_c.dll"
        if (Test-Path $tempDll) { $resolvedDll = $tempDll }
    }
}
if ($resolvedDll -and (Test-Path $resolvedDll)) {
    foreach ($dest in @($OutDir, (Join-Path $OutDir "daemon"), (Join-Path $OutDir "cli"))) {
        Copy-Item $resolvedDll -Destination (Join-Path $dest "epzero_c.dll") -Force
    }
    Write-Host "Bundled native epzero_c.dll into App, Daemon, and CLI staging folders."
} elseif ($AllowFallbackOnly) {
    Write-Warning "epzero_c.dll not found; packaged Kairo will fall back to Python worker / DPAPI SIMD store."
} else {
    throw "Missing epzero_c.dll. Pass -EpzeroDllPath (./scripts/Get-ReleaseEpzero.ps1) or explicitly choose -AllowFallbackOnly for local development."
}
Copy-Item (Join-Path $PSScriptRoot "Package.appxmanifest") -Destination (Join-Path $OutDir "AppxManifest.xml") -Force
# Kairo looks for models\manifest.json next to, or above, its executable. The weights are not packaged.
$modelsOut = Join-Path $OutDir "models"
New-Item -ItemType Directory -Force -Path (Join-Path $modelsOut "onnx") | Out-Null
foreach ($file in "manifest.json", "manifest.sig", "manifest_pubkey.pem", "onnx\labels.json", "onnx\vocab.json") {
    Copy-Item (Join-Path $root "models\$file") -Destination (Join-Path $modelsOut $file) -Force
}

# Stage Epzero stdio worker so packaged Kairo can use C++20 HNSW + BM25 + WAL RAG
$pythonOut = Join-Path $OutDir "python"
New-Item -ItemType Directory -Force -Path $pythonOut | Out-Null
Copy-Item (Join-Path $root "python\epzero_worker.py") -Destination (Join-Path $pythonOut "epzero_worker.py") -Force

# Stage required MSIX visual assets declared in Package.appxmanifest
$assetsOut = Join-Path $OutDir "Assets"
New-Item -ItemType Directory -Force -Path $assetsOut | Out-Null
$requiredAssets = @{
    "StoreLogo.png"          = 50
    "Square44x44Logo.png"    = 44
    "Square150x150Logo.png"  = 150
}
Add-Type -AssemblyName System.Drawing
foreach ($entry in $requiredAssets.GetEnumerator()) {
    $srcAsset = Join-Path $PSScriptRoot ("Assets\" + $entry.Key)
    $dstAsset = Join-Path $assetsOut $entry.Key
    if (Test-Path $srcAsset) {
        Copy-Item $srcAsset -Destination $dstAsset -Force
    } else {
        $sz = $entry.Value
        $bmp = New-Object System.Drawing.Bitmap($sz, $sz)
        $g = [System.Drawing.Graphics]::FromImage($bmp)
        $g.Clear([System.Drawing.Color]::FromArgb(14, 17, 23))
        $brush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(20, 184, 166))
        $font = New-Object System.Drawing.Font("Segoe UI", [float]($sz * 0.55), [System.Drawing.FontStyle]::Bold, [System.Drawing.GraphicsUnit]::Pixel)
        $sf = New-Object System.Drawing.StringFormat
        $sf.Alignment = [System.Drawing.StringAlignment]::Center
        $sf.LineAlignment = [System.Drawing.StringAlignment]::Center
        $g.DrawString("K", $font, $brush, (New-Object System.Drawing.RectangleF(0, 0, $sz, $sz)), $sf)
        $bmp.Save($dstAsset, [System.Drawing.Imaging.ImageFormat]::Png)
        $sf.Dispose(); $font.Dispose(); $brush.Dispose(); $g.Dispose(); $bmp.Dispose()
    }
}

Write-Host "MSIX staging ready at $OutDir"
Write-Host "To seal & sign on a machine with Windows SDK:"
$version = ([xml](Get-Content (Join-Path $OutDir 'AppxManifest.xml') -Raw)).Package.Identity.Version
Write-Host "  makeappx pack /d `"$OutDir`" /p Kairo_${version}_x64.msix"
Write-Host "  signtool sign /fd SHA256 /f <cert.pfx> /p <pwd> Kairo_${version}_x64.msix"
