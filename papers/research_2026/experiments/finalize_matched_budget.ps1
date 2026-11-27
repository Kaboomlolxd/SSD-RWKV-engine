# Finish a fully recorded experiment. Optionally chain after a running driver's
# process exits. This does not start scoring, change the protocol, or submit work.
param([int]$AfterProcess = 0)
$ErrorActionPreference = 'Stop'
function Get-StudySha256([string]$Path) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($Path)
    try { return [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-','').ToLowerInvariant() }
    finally { $stream.Dispose(); $sha.Dispose() }
}
$rootDir = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$papersDir = Join-Path $rootDir 'papers/research_2026'
$records = Join-Path $papersDir 'evidence/2026-11-24-matched-budget'
$python = Join-Path $rootDir '.venv-cpu/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = (Get-Command python).Source }
if ($AfterProcess -gt 0) {
    $driver = Get-Process -Id $AfterProcess -ErrorAction SilentlyContinue
    if ($driver) { $driver.WaitForExit() }
}
if (-not (Test-Path -LiteralPath (Join-Path $records 'evidence_hashes.json'))) {
    throw 'The driver did not complete all eight runs and the analysis. No final paper was generated.'
}
$replica = Join-Path $rootDir ('tmp/budget-review-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $replica | Out-Null
foreach ($name in @('protocol','windows','small_fp16','small_uniform','small_control','small_norm','large_fp16','large_uniform','large_control','large_norm')) {
    Copy-Item -LiteralPath (Join-Path $records "$name.json") -Destination $replica
}
& $python (Join-Path $PSScriptRoot 'matched_budget.py') analyze --out $replica
if ($LASTEXITCODE) { throw 'Offline analysis failed' }
foreach ($name in @('analysis.json','evidence_hashes.json')) {
    if ((Get-StudySha256 (Join-Path $replica $name)) -ne
        (Get-StudySha256 (Join-Path $records $name))) { throw "Regeneration mismatch: $name" }
}
& $python (Join-Path $PSScriptRoot 'publish_budget_results.py') --stage both
if ($LASTEXITCODE) { throw 'Independent audit or manuscript update failed' }
& (Join-Path $papersDir 'build.ps1')
$pdf = Join-Path $papersDir 'main_technical_report.pdf'
$render = Join-Path $replica 'pages'
New-Item -ItemType Directory -Path $render | Out-Null
& pdftoppm -r 92 -png $pdf (Join-Path $render 'page')
if ($LASTEXITCODE) { throw 'PDF rendering failed' }
& pdftotext -enc UTF-8 -layout $pdf (Join-Path $papersDir 'main_technical_report.extracted.txt')
if ($LASTEXITCODE) { throw 'PDF text extraction failed' }
$findings = Select-String -LiteralPath (Join-Path $papersDir 'main_technical_report.build.log') -Pattern 'Overfull|undefined references|LaTeX Warning: (Citation|Reference)'
$files = @('sources/main_technical_report.md','main_technical_report.md','main_technical_report.tex','main_technical_report.pdf')
$hashes = [ordered]@{}
foreach ($file in $files) { $hashes[$file] = Get-StudySha256 (Join-Path $papersDir $file) }
$summary = [ordered]@{
    updated_utc=[datetime]::UtcNow.ToString('o'); offline_summary_and_evidence_hashes_reproduced=$true
    independent_record_audit='192 rows; means, target/reference identities, primary and fidelity deltas, budgets, and prefix checks'
    paper_sha256=$hashes; rendered_pages=@(Get-ChildItem -LiteralPath $render -Filter 'page-*.png').Count
    build_warnings=@($findings | ForEach-Object { $_.Line })
}
$summary | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 -LiteralPath (Join-Path $records 'manuscript_build_report.txt')
Write-Output "Completed and rendered paper. Local page images: $render"
