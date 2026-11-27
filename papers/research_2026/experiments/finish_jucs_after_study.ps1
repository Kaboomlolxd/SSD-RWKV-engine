# One-shot finalization on this host. Native jobs remain owned by their
# original drivers. This script never schedules another run or changes inputs.
param([int]$DriverId = 0)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$studyDir = Join-Path $repo 'papers/research_2026/evidence/2026-11-24-calibrated-allocation'
if ($DriverId -gt 0) {
    $driver = Get-Process -Id $DriverId -ErrorAction SilentlyContinue
    if ($driver) {$driver.WaitForExit()}
}
if (-not (Test-Path -LiteralPath (Join-Path $studyDir 'manuscript_build.txt'))) {
    throw 'The native, grammar, probe, and manuscript stages did not all complete. Inspect the experiment logs before finalizing.'
}
$venvPython=Join-Path $repo '.venv-cpu/Scripts/python.exe'
& $venvPython (Join-Path $PSScriptRoot 'finalize_allocation_submission.py')
if ($LASTEXITCODE -ne 0) {throw 'Journal build or review archive audit failed.'}
