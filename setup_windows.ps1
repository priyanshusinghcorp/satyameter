# Satyameter Windows setup.
# Run from PowerShell in the project folder:
#   Set-ExecutionPolicy -Scope Process Bypass
#   .\setup_windows.ps1
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "Checking for Python 3.12..."
$pythonCmd = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.12 --version *> $null
    if ($LASTEXITCODE -eq 0) { $pythonCmd = @("py", "-3.12") }
}
if (-not $pythonCmd -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $version = & python -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"
    if ($version -eq "3.12") { $pythonCmd = @("python") }
}
if (-not $pythonCmd) {
    Write-Error "Python 3.12 was not found. Install it from https://www.python.org/downloads/ and run this script again."
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment in .venv..."
    if ($pythonCmd.Length -gt 1) { & $pythonCmd[0] $pythonCmd[1] -m venv .venv } else { & $pythonCmd[0] -m venv .venv }
}

$venvPython = ".venv\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip

Write-Host "Installing CPU-only PyTorch..."
& $venvPython -m pip install "torch==2.5.1" --index-url "https://download.pytorch.org/whl/cpu"

Write-Host "Installing project dependencies..."
& $venvPython -m pip install -r requirements.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env. Add your GROQ_API_KEY to it before starting the app."
}

Write-Host "Running environment checks..."
& $venvPython -m satyameter.cli doctor

Write-Host ""
Write-Host "Setup complete. Start the app with: .\run_app.bat"
