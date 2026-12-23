[CmdletBinding()]
param([switch]$Etendu)
. "$PSScriptRoot\Common.ps1"
Require-Venv
Write-Host '[1/3] Reprise des modeles dans votre installation existante...'
Invoke-Checked $VenvPython @('-m','scripts.install_models')
Write-Host '[2/3] Verification des sources, des poids, du GPU et du pipeline...'
& "$PSScriptRoot\Test-Rapide.ps1" -Etendu:$Etendu
Write-Host '[3/3] Tests reussis. Demarrage du studio...'
& "$PSScriptRoot\Lancer.ps1"
