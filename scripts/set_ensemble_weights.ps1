param(
    [double]$DebertaWeight = 0.5,
    [double]$TextCNNWeight = 0.5
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$envPath = Join-Path $projectRoot ".env"

if (-not (Test-Path $envPath)) {
    throw ".env was not found. Copy .env.example to .env and add your API key first."
}

if ([double]::IsNaN($DebertaWeight) -or [double]::IsInfinity($DebertaWeight) -or $DebertaWeight -lt 0) {
    throw "DeBERTa weight must be a finite, non-negative number."
}
if ([double]::IsNaN($TextCNNWeight) -or [double]::IsInfinity($TextCNNWeight) -or $TextCNNWeight -lt 0) {
    throw "TextCNN weight must be a finite, non-negative number."
}
if (($DebertaWeight + $TextCNNWeight) -le 0) {
    throw "At least one of the two weights must be greater than zero."
}

$backupPath = "$envPath.backup"
Copy-Item $envPath $backupPath -Force
$content = [System.IO.File]::ReadAllText($envPath)

function Set-EnvValue([string]$text, [string]$key, [string]$value) {
    $pattern = "(?m)^[ \t]*#?[ \t]*" + [regex]::Escape($key) + "[ \t]*=.*$"
    $replacement = "$key=$value"
    if ([regex]::IsMatch($text, $pattern)) {
        return [regex]::Replace($text, $pattern, $replacement)
    }
    if ($text.Length -gt 0 -and -not $text.EndsWith("`n")) { $text += "`r`n" }
    return $text + $replacement + "`r`n"
}

$content = Set-EnvValue $content "ENSEMBLE_DEBERTA_WEIGHT" ([string]$DebertaWeight)
$content = Set-EnvValue $content "ENSEMBLE_TEXTCNN_WEIGHT" ([string]$TextCNNWeight)
[System.IO.File]::WriteAllText($envPath, $content, [System.Text.UTF8Encoding]::new($false))

$scale = [Math]::Max($DebertaWeight, $TextCNNWeight)
$dScaled = $DebertaWeight / $scale
$cScaled = $TextCNNWeight / $scale
$total = $dScaled + $cScaled
$dPercent = 100 * $dScaled / $total
$cPercent = 100 * $cScaled / $total
Write-Host ("Ensemble weights saved: DeBERTa {0:N1}% / TextCNN {1:N1}%" -f $dPercent, $cPercent) -ForegroundColor Green
Write-Host "The values are used as configured; they are not tuned accuracy claims."
Write-Host "Your previous .env file was backed up. The API key was not displayed."
