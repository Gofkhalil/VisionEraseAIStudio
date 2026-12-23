param([switch]$Etendu)
. "$PSScriptRoot\Common.ps1"
Require-Venv
Invoke-Checked $VenvPython @('-m','scripts.check_env')
Invoke-Checked $VenvPython @('-m','unittest','discover','-v')
$PreviousStore = $env:VISIONERASE_OUTPUTS
try {
    $env:VISIONERASE_OUTPUTS = Join-Path $ProjectRoot 'outputs\recette-sessions'
    Invoke-Checked $VenvPython @('-m','scripts.smoke','--neural','--out','outputs/recette')
    if ($Etendu) {
        Invoke-Checked $VenvPython @('-m','scripts.smoke','--neural','--qualification','--out','outputs/qualification')
    }
} finally { $env:VISIONERASE_OUTPUTS = $PreviousStore }
