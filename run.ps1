$ErrorActionPreference = 'Stop'
$runtime = if ($env:SPIDER_PYTHON -and (Test-Path -LiteralPath $env:SPIDER_PYTHON)) { $env:SPIDER_PYTHON } else { Join-Path $PSScriptRoot '.venv\Scripts\python.exe' }
if (!(Test-Path -LiteralPath $runtime)) {
    $python = Get-Command python -ErrorAction SilentlyContinue
    $bundle = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
    if ($python) { $runtime = $python.Source }
    elseif (Test-Path -LiteralPath $bundle) { $runtime = $bundle }
    else { $runtime = (Get-Command py).Source }
}
$addons = Join-Path $PSScriptRoot '.deps'
$oldPath = $env:PYTHONPATH
Push-Location $PSScriptRoot
try {
    if (Test-Path -LiteralPath $addons) { $env:PYTHONPATH = "$addons;$oldPath" }
    & $runtime @args
    $status = $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $oldPath
    Pop-Location
}
exit $status
