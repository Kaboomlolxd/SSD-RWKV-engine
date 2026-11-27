param([switch]$IncludeWorkingNote)

$ErrorActionPreference = 'Stop'
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) { $python = Get-Command "..\..\.venv-cpu\Scripts\python.exe" -ErrorAction SilentlyContinue }
if (-not $python) { throw 'Python is required to generate the TeX sources.' }
$paperNames = @('main_technical_report')
if ($IncludeWorkingNote) { $paperNames += '01_recurrent_control_precision' }
$generatorArguments = @()
foreach ($paperName in $paperNames) { $generatorArguments += @('--paper', $paperName) }
& $python.Source (Join-Path $PSScriptRoot 'generate_preprints.py') @generatorArguments
if ($LASTEXITCODE -ne 0) { throw 'Markdown to TeX conversion failed.' }
$sources = $paperNames | ForEach-Object { Get-Item (Join-Path $PSScriptRoot ($_ + '.tex')) }
if (-not $sources) { throw 'No TeX sources found.' }
foreach ($source in $sources) {
    for ($pass = 1; $pass -le 2; $pass++) {
        $log = Join-Path $PSScriptRoot ($source.BaseName + '.build.log')
        Push-Location $PSScriptRoot
        try { & pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error $source.Name *> $log }
        finally { Pop-Location }
        if ($LASTEXITCODE -ne 0) {
            Get-Content $log -Tail 45
            throw "pdflatex failed for $($source.Name) on pass $pass"
        }
    }
}
