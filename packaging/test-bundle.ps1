param([Parameter(Mandatory)][string]$Archive)
$ErrorActionPreference = "Stop"
$expected = (Get-FileHash -LiteralPath $env:KAIRO_EPZERO_DLL).Hash
$scratch = Join-Path $env:TEMP ("kairo-bundle-" + [guid]::NewGuid())
$root = Join-Path $scratch "unpacked"
Expand-Archive -LiteralPath $Archive -DestinationPath $root
foreach ($folder in @($root, "$root\daemon", "$root\cli")) {
    if ((Get-FileHash -LiteralPath "$folder\epzero_c.dll").Hash -ne $expected) {
        throw "Native library mismatch in $folder"
    }
}
# Do not let the release job's external DLL override mask missing packaged files.
$previous = $env:KAIRO_EPZERO_DLL, $env:KAIRO_DATA_DIR, $env:KAIRO_PYTHON
Push-Location "$root\cli"
try {
    $env:KAIRO_EPZERO_DLL = $null
    $env:KAIRO_DATA_DIR = Join-Path $scratch "data"
    $env:KAIRO_PYTHON = Join-Path $scratch "no-python.exe"
    foreach ($attempt in 1..2) {
        $output = & .\kairo.exe rag-health
        if ($LASTEXITCODE -ne 0) { throw "Packaged rag-health failed on start $attempt" }
        $health = ($output | ConvertFrom-Json).vectorStore
        if ($health.Backend -notlike 'Epzero Native*' -or $health.Version -ne '1.4.1') {
            throw "Unexpected packaged backend on start $attempt ($($health.Backend) $($health.Version))"
        }
        Write-Host "Start $attempt loaded $($health.Backend) $($health.Version)"
    }
    $legacy = Join-Path $env:KAIRO_DATA_DIR "epzero_store"
    New-Item -ItemType Directory -Path $legacy -Force | Out-Null
    Set-Content -LiteralPath (Join-Path $legacy "_kairo_sources.json") -Value '{"prior.md":{}}'
    $output = & .\kairo.exe rag-health
    if ($LASTEXITCODE -ne 0) { throw "Missing legacy runtime prevented startup" }
    $health = ($output | ConvertFrom-Json).vectorStore
    if ($health.Version -ne "fallback" -or $health.Advice -notlike '*Restore the Python worker*') {
        throw "Missing legacy runtime must be visible in store health"
    }
    Write-Host "Unavailable Python library preserved with an explicit health warning."
} finally {
    Pop-Location
    $env:KAIRO_EPZERO_DLL, $env:KAIRO_DATA_DIR, $env:KAIRO_PYTHON = $previous
}
