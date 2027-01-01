#Requires -Version 7.4
# Build Kairo.Tests in Release first and set KAIRO_EPZERO_DLL to the released library.
[CmdletBinding()]
param(
    [ValidateSet('prepared', 'written', 'flushed', 'committed', 'removed', 'retired')]
    [string]$InterruptAt,
    [string]$Fixture
)
$ErrorActionPreference = 'Stop'
$bin = Join-Path $PSScriptRoot '..\tests\Kairo.Tests\bin\Release\net8.0-windows10.0.19041.0'
foreach ($name in 'Kairo.Core', 'Kairo.Platform', 'Kairo.Inference') {
    [void][Reflection.Assembly]::LoadFrom((Join-Path $bin "$name.dll"))
}
function Open-FixtureStore([string]$Path) {
    $store = [Kairo.Inference.NativeEpzeroVectorStore]::new($Path, 16, $env:KAIRO_EPZERO_DLL)
    if (!$store.IsAvailable) { throw $store.StartError }
    return $store
}
function New-FixtureChunk([int]$Index, [string]$Text) {
    $vector = [float[]]::new(16)
    $vector[$Index] = 1
    return [Kairo.Inference.RagChunkPayload]::new($Index, $Text, $vector)
}
if ($InterruptAt) {
    if (!$Fixture -or !(Test-Path -LiteralPath (Join-Path $Fixture 'probe.fixture'))) {
        throw 'A parent process must initialize the disposable store.'
    }
    $store = Open-FixtureStore $Fixture
    $property = $store.GetType().GetProperty('ReplacementObserver', [Reflection.BindingFlags]'NonPublic,Instance')
    $property.SetValue($store, [Action[string]]{
        param($Stage)
        if ($Stage -eq $InterruptAt) { [Environment]::Exit(73) }
    })
    [void]$store.UpsertSource('spec.md', '', '', 'new', [Kairo.Inference.RagChunkPayload[]]@(
        (New-FixtureChunk 0 'delta'), (New-FixtureChunk 1 'epsilon')
    ))
    throw "Did not reach $InterruptAt"
}

foreach ($stage in 'prepared', 'written', 'flushed', 'committed', 'removed', 'retired') {
    $dir = [IO.Directory]::CreateTempSubdirectory('kairo-recovery-').FullName
    try {
        [IO.File]::WriteAllText((Join-Path $dir 'probe.fixture'), $stage)
        $store = Open-FixtureStore $dir
        try {
            [void]$store.UpsertSource('Spec.md', '', '', 'old', [Kairo.Inference.RagChunkPayload[]]@(
                (New-FixtureChunk 0 'alpha'), (New-FixtureChunk 1 'beta'), (New-FixtureChunk 2 'gamma')
            ))
        } finally { $store.Dispose() }
        & (Join-Path $PSHOME 'pwsh.exe') -NoProfile -NonInteractive -File $PSCommandPath -InterruptAt $stage -Fixture $dir
        if ($LASTEXITCODE -ne 73) { throw "Unexpected child exit $LASTEXITCODE at $stage" }
        $keepOld = $stage -in 'prepared', 'written', 'flushed'
        $expected = if ($keepOld) { 'old' } else { 'new' }
        $count = if ($keepOld) { 3 } else { 2 }
        foreach ($pass in 1, 2) {
            $store = Open-FixtureStore $dir
            try {
                $sources = $store.ListSources()
                if ($sources.Count -ne 1 -or $sources[0].Sha256 -ne $expected -or $store.ChunkCount -ne $count) {
                    throw "Inconsistent revision after $stage on open $pass"
                }
            } finally { $store.Dispose() }
        }
        Write-Output "PASS $stage recovered $expected twice"
    } finally {
        $actual = (Resolve-Path -LiteralPath $dir).Path
        $temp = [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetTempPath())
        if ([IO.Path]::GetDirectoryName($actual) -eq $temp -and [IO.Path]::GetFileName($actual).StartsWith('kairo-recovery-')) {
            Remove-Item -LiteralPath $actual -Recurse -Force
        }
    }
}
# GitHub Actions propagates LASTEXITCODE after the script returns. The expected
# child exit (73) has already been checked along with both reopens at each stage.
exit 0
