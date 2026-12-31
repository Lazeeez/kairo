<#
.SYNOPSIS
    Compiles Epzero's native C++20 C ABI shared library (epzero_c.dll) from a sibling Epzero
    repository and copies it into Kairo's output directories for zero-subprocess P/Invoke RAG.
.PARAMETER EpzeroRepo
    Path to the Epzero repository root (defaults to ..\Epzero relative to this Kairo repo).
.PARAMETER Configuration
    Build configuration (Release or Debug). Defaults to Release.
.PARAMETER BuildDir
    CMake build directory. Defaults to $env:TEMP\epzero-win-build.
.PARAMETER OutputDirs
    Optional explicit list of destination directories to copy epzero_c.dll into.
    When omitted, copies into every built Kairo bin\<Configuration>\net8.0-windows10.0.19041.0 folder.
#>
param(
    [string]$EpzeroRepo = "",
    [ValidateSet("Release", "Debug")]
    [string]$Configuration = "Release",
    [string]$BuildDir = (Join-Path $env:TEMP "epzero-win-build"),
    [string[]]$OutputDirs = @()
)

$ErrorActionPreference = "Stop"
$KairoRoot = Split-Path -Parent $PSScriptRoot

if ([string]::IsNullOrWhiteSpace($EpzeroRepo)) {
    $EpzeroRepo = Join-Path (Split-Path -Parent $KairoRoot) "Epzero"
}
$EpzeroRepo = [System.IO.Path]::GetFullPath($EpzeroRepo)
$EngineDir = Join-Path $EpzeroRepo "engine"

if (-not (Test-Path (Join-Path $EngineDir "CMakeLists.txt"))) {
    throw "Epzero engine CMakeLists.txt not found at '$EngineDir'. Pass -EpzeroRepo <path-to-Epzero>."
}

$cmake = Get-Command cmake -ErrorAction SilentlyContinue
if (-not $cmake) {
    throw "cmake was not found on PATH. Install CMake 3.20+ and Visual Studio C++ Build Tools (MSVC)."
}

Write-Host "=== Building Native Epzero C ABI (epzero_c.dll) ===" -ForegroundColor Cyan
Write-Host "  Epzero engine : $EngineDir" -ForegroundColor Gray
Write-Host "  Build dir     : $BuildDir" -ForegroundColor Gray
Write-Host "  Configuration : $Configuration" -ForegroundColor Gray

& $cmake.Source -S $EngineDir -B $BuildDir `
    -DCMAKE_BUILD_TYPE=$Configuration `
    -DEPZERO_BUILD_C_API=ON `
    -DEPZERO_BUILD_TESTS=OFF `
    -DEPZERO_BUILD_BENCH=OFF `
    -DEPZERO_BUILD_NODE=OFF `
    -DEPZERO_BUILD_PYTHON=OFF `
    -DEPZERO_BUILD_CUDA=OFF
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed (exit code $LASTEXITCODE)." }

& $cmake.Source --build $BuildDir --config $Configuration --target epzero_c --parallel
if ($LASTEXITCODE -ne 0) { throw "CMake build of epzero_c failed (exit code $LASTEXITCODE)." }

$candidates = @(
    (Join-Path $BuildDir "$Configuration\epzero_c.dll"),
    (Join-Path $BuildDir "epzero_c.dll")
)
$dllPath = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $dllPath) {
    throw "Build succeeded but epzero_c.dll was not found in: $($candidates -join ', ')"
}

Write-Host "  Built DLL     : $dllPath" -ForegroundColor Green

if ($OutputDirs.Count -eq 0) {
    $tfm = "net8.0-windows10.0.19041.0"
    $defaultTargets = @(
        (Join-Path $KairoRoot "src\Kairo.Inference\bin\$Configuration\$tfm"),
        (Join-Path $KairoRoot "src\Kairo.Daemon\bin\$Configuration\$tfm"),
        (Join-Path $KairoRoot "src\Kairo.App\bin\$Configuration\$tfm"),
        (Join-Path $KairoRoot "src\Kairo.Cli\bin\$Configuration\$tfm"),
        (Join-Path $KairoRoot "tests\Kairo.Tests\bin\$Configuration\$tfm")
    )
    $existingTargets = $defaultTargets | Where-Object { Test-Path $_ }
    if ($existingTargets.Count -eq 0) {
        $OutputDirs = @($defaultTargets[0])
    } else {
        $OutputDirs = $existingTargets
    }
}

foreach ($dir in $OutputDirs) {
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    Copy-Item -Path $dllPath -Destination (Join-Path $dir "epzero_c.dll") -Force
    Write-Host "  Copied to     : $(Join-Path $dir 'epzero_c.dll')" -ForegroundColor Yellow
}

Write-Host "`nNative Epzero C ABI is ready. Kairo will automatically load epzero_c.dll in-process." -ForegroundColor Green
Write-Host "  Or override via env: `$env:KAIRO_EPZERO_DLL = '$dllPath'" -ForegroundColor Cyan
