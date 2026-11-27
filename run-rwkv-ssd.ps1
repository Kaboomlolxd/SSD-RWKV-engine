param(
    [string]$Config = (Join-Path $PSScriptRoot "rwkv-ssd.yaml"),
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath $Config -PathType Leaf)) {
    $example = Join-Path $PSScriptRoot "rwkv-ssd.example.yaml"
    throw "Config not found: $Config`nBuild a pack using the README quick start, then copy '$example' to '$Config'. Adjust pack_dir and checkpoint_path if your model files are elsewhere."
}

Push-Location $PSScriptRoot
try {
    $arguments = @("-m", "app.serve", "--config", $Config)
    if (-not $NoBrowser) { $arguments += "--open-browser" }
    & python @arguments
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    Pop-Location
}
