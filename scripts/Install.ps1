[CmdletBinding()]
param()
. "$PSScriptRoot\Common.ps1"
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -or -not (Get-Command ffprobe -ErrorAction SilentlyContinue)) {
    throw 'FFmpeg et FFprobe doivent etre dans le PATH. Installer avec winget install --id Gyan.FFmpeg -e puis rouvrir PowerShell.'
}
if (-not (Test-Path -LiteralPath $VenvPython)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        Invoke-Checked 'py' @('-3.12', '-m', 'venv', '.venv')
    } else {
        Invoke-Checked 'python' @('-c', 'import sys; assert sys.version_info[:2] == (3, 12), sys.version')
        Invoke-Checked 'python' @('-m', 'venv', '.venv')
    }
}
Invoke-Checked $VenvPython @('-c', 'import sys; assert sys.version_info[:2] == (3, 12), sys.version')
Invoke-Checked $VenvPython @('-m','pip','install','torch==2.8.0+cu128','torchvision==0.23.0+cu128','--index-url','https://download.pytorch.org/whl/cu128')
Invoke-Checked $VenvPython @('-m','pip','install','-r','configs/windows-py312.lock')
Invoke-Checked $VenvPython @('-m','pip','check')
Invoke-Checked $VenvPython @('-m','scripts.check_env','--no-weights')
& "$PSScriptRoot\Install-Models.ps1"
& "$PSScriptRoot\Verify.ps1"
Write-Host 'Installation terminee. Executer scripts\Test-Rapide.ps1 pour la recette du pipeline sur ce GPU.'
