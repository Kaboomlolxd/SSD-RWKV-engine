$ErrorActionPreference = 'Stop'
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) { $python = Get-Command "..\..\.venv-cpu\Scripts\python.exe" -ErrorAction SilentlyContinue }
if (-not $python) { throw 'Python is required to generate the TeX sources.' }
& $python.Source (Join-Path $PSScriptRoot 'generate_preprints.py')
if ($LASTEXITCODE -ne 0) { throw 'Markdown to TeX conversion failed.' }
$sources = @('main_technical_report.tex', '01_recurrent_control_precision.tex') | ForEach-Object { Get-Item (Join-Path $PSScriptRoot $_) }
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
