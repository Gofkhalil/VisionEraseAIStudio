. "$PSScriptRoot\Common.ps1"
Require-Venv
Invoke-Checked $VenvPython @('-m','scripts.install_models')
Invoke-Checked $VenvPython @('-m','scripts.install_models','--check')
