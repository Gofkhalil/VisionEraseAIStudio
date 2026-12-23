. "$PSScriptRoot\Common.ps1"
Require-Venv
Invoke-Checked $VenvPython @('-m','scripts.check_env')
