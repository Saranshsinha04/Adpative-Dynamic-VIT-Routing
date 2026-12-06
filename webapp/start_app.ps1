$ErrorActionPreference = "Stop"

$WebappRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $WebappRoot "backend"
$FrontendDir = Join-Path $WebappRoot "frontend"
$VenvPython = Join-Path $BackendDir ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Backend virtual environment not found at $VenvPython. See webapp/README.md for setup."
}

Write-Host "Starting SKDR-ViT CUDA FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Process powershell -WorkingDirectory $BackendDir -ArgumentList @(
    "-NoExit",
    "-Command",
    "& '$VenvPython' -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
)

Write-Host "Starting SKDR-ViT React Vite Frontend on http://127.0.0.1:5173 ..." -ForegroundColor Cyan
Start-Process powershell -WorkingDirectory $FrontendDir -ArgumentList @(
    "-NoExit",
    "-Command",
    "npm run dev -- --port 5173"
)

Write-Host ""
Write-Host "Both servers launched in separate windows:" -ForegroundColor White
Write-Host "  Backend API & Built SPA : http://127.0.0.1:8000/" -ForegroundColor Green
Write-Host "  Frontend Dev Server     : http://127.0.0.1:5173/" -ForegroundColor Cyan
