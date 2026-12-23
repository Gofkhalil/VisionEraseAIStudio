param([int]$Port = 7860)
. "$PSScriptRoot\Common.ps1"
Require-Venv
Invoke-Checked $VenvPython @('-m','scripts.install_models','--check')
Write-Host "Ouvrir http://127.0.0.1:$Port"
Invoke-Checked $VenvPython @('-m','uvicorn','backend.api:app','--host','127.0.0.1','--port',"$Port",'--workers','1')
