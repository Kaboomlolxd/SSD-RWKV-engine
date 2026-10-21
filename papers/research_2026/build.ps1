$ErrorActionPreference = 'Stop'
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) { $python = Get-Command "..\..\.venv-cpu\Scripts\python.exe" -ErrorAction SilentlyContinue }
if (-not $python) { throw 'Python is required to generate the TeX sources.' }
& $python.Source (Join-Path $PSScriptRoot 'build_manuscripts.py')
if ($LASTEXITCODE -ne 0) { throw 'Markdown to TeX conversion failed.' }
$sources = Get-ChildItem -File -Filter '*.tex' | Sort-Object Name
if (-not $sources) { throw 'No TeX sources found.' }
foreach ($source in $sources) {
    for ($pass = 1; $pass -le 2; $pass++) {
        $log = Join-Path $PSScriptRoot ($source.BaseName + '.build.log')
        & xelatex -interaction=nonstopmode -halt-on-error $source.Name *> $log
        if ($LASTEXITCODE -ne 0) {
            Get-Content $log -Tail 45
            throw "xelatex failed for $($source.Name) on pass $pass"
        }
    }
}
