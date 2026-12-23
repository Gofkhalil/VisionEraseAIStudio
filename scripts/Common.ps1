$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$VenvPython = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Echec ($LASTEXITCODE) de $Executable $($Arguments -join ' ')" }
}
function Require-Venv {
    if (-not (Test-Path -LiteralPath $VenvPython)) { throw 'Executer scripts\Install.ps1 en premier.' }
}
