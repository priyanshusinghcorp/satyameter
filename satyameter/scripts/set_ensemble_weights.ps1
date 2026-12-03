$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$envPath = Join-Path $projectRoot ".env"

if (-not (Test-Path $envPath)) {
    throw ".env was not found. Create it from .env.example and add your API key first."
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

$content = Set-EnvValue $content "TEXTCNN_DEBERTA_WEIGHT" "0.9"
$content = Set-EnvValue $content "TEXTCNN_CNN_WEIGHT" "0.1"
[System.IO.File]::WriteAllText($envPath, $content, [System.Text.UTF8Encoding]::new($false))
Write-Host "Ensemble weights set to DeBERTa=0.9 and TextCNN=0.1." -ForegroundColor Green
Write-Host "Existing .env backed up to .env.backup. API credentials were not displayed."
