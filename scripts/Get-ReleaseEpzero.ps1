<# Fetch the exact Windows ABI tested with this release. #>
param([string]$Destination = (Join-Path $env:TEMP "kairo-epzero-1.4.1"))
$ErrorActionPreference = "Stop"
$archive = Join-Path $Destination "epzero_c-windows-x64-v1.4.1.tar.gz"
$expected = "6c7b1ad1d38adb76a9921d18647299fb747f0674d9d04c6898fcd326240e3ba1"
New-Item -ItemType Directory -Force -Path $Destination | Out-Null
if (!(Test-Path -LiteralPath $archive)) {
    Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/Lazeeez/Epzero/releases/download/v1.4.1/epzero_c-windows-x64-v1.4.1.tar.gz" -OutFile $archive
}
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expected) {
    throw "Unexpected Epzero archive checksum at $archive"
}
& tar.exe -xzf $archive -C $Destination
if ($LASTEXITCODE -ne 0) { throw "Could not extract Epzero" }
$dll = (Resolve-Path -LiteralPath (Join-Path $Destination "lib\epzero_c.dll")).Path
if ($env:GITHUB_ENV) {
    "KAIRO_EPZERO_DLL=$dll" | Out-File $env:GITHUB_ENV -Encoding utf8 -Append
    "KAIRO_REQUIRE_NATIVE=1" | Out-File $env:GITHUB_ENV -Encoding utf8 -Append
}
$dll
