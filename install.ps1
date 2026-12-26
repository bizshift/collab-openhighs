# Installs the PC tools into this folder (.venv). Run install.bat, or: powershell -ExecutionPolicy Bypass -File install.ps1
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host 'Installing uv, which manages Python and the packages (from astral.sh)...'
    powershell -NoProfile -ExecutionPolicy Bypass -Command 'irm https://astral.sh/uv/install.ps1 | iex'
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'uv was not installed. See https://docs.astral.sh/uv/' }
}
Write-Host 'Installing the packages...'
uv sync --frozen
if ($LASTEXITCODE -ne 0) { throw 'The packages could not be installed. The message above shows why.' }

Write-Host ''
Write-Host 'Installed.' -ForegroundColor Green
Write-Host 'Start the studio:  double-click start.bat'
Write-Host 'Optional, to let Claude Code use pictures and folders on this PC:'
Write-Host "  claude mcp add studio-pc -- uv --directory `"$PSScriptRoot`" run ltx_studio_mcp.py"
