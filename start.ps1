# WordVision Setup + Run
# Run this from the folder that contains backend/ and frontend/

Write-Host ""
Write-Host "WordVision — Local AI Pipeline" -ForegroundColor Cyan
Write-Host "Ollama Vision + LLaMA3 + Stable Diffusion + RTX 4080" -ForegroundColor DarkCyan
Write-Host ""

$ROOT = Split-Path -Parent $MyInvocation.MyCommand.Path

# ── Backend ──────────────────────────────────────────────────────────────────
Write-Host "[1/4] Setting up Python backend..." -ForegroundColor Yellow
Set-Location "$ROOT\backend"

if (-not (Test-Path "venv")) {
    python -m venv venv
    Write-Host "  Created venv" -ForegroundColor Green
}

# Activate venv
& "$ROOT\backend\venv\Scripts\Activate.ps1"

Write-Host "[2/4] Installing Python packages..." -ForegroundColor Yellow
pip install -r requirements.txt --quiet

Write-Host "[3/4] Installing frontend..." -ForegroundColor Yellow
Set-Location "$ROOT\frontend"
npm install --legacy-peer-deps --silent

Write-Host ""
Write-Host "[4/4] Starting servers..." -ForegroundColor Yellow
Write-Host ""
Write-Host "  Backend:  http://localhost:5000" -ForegroundColor Green
Write-Host "  Frontend: http://localhost:3000" -ForegroundColor Green
Write-Host ""
Write-Host "  Make sure Ollama is running: ollama serve" -ForegroundColor DarkYellow
Write-Host "  Ctrl+C to stop" -ForegroundColor DarkGray
Write-Host ""

# Start backend in background
$backend = Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$ROOT\backend'; .\venv\Scripts\Activate.ps1; python app.py" -PassThru

# Start frontend
Set-Location "$ROOT\frontend"
$env:BROWSER = "none"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$ROOT\frontend'; npm start"

Write-Host "Both servers started. Open http://localhost:3000" -ForegroundColor Cyan
