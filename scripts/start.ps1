param([int]$Port = 8000)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$projectPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw 'Project environment is missing. Run scripts\start.bat to install it first.'
}
Write-Host "Dashboard: http://127.0.0.1:$Port"
& $projectPython -m uvicorn backend.app.main:app --host 0.0.0.0 --port $Port
exit $LASTEXITCODE
