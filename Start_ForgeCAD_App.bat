@echo off
title ForgeCAD Studio -- Standalone App Launcher
cd /d "%~dp0"

echo ============================================================================
echo   ForgeCAD Studio -- Hybrid Multi-Agent Prompt ^& Image-to-CAD Engine
echo ============================================================================

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] Creating Python 3.11 virtual environment and installing ForgeCAD...
    uv venv .venv --python 3.11 --clear
    call .venv\Scripts\activate.bat
    uv pip install -e .
) else (
    call .venv\Scripts\activate.bat
)

echo.
echo [2/2] Starting ForgeCAD Studio on http://localhost:8080 ...
echo       Opening your default browser automatically in 2 seconds...
echo       (Close this window anytime to stop the server)
echo.

start "" cmd /c "timeout /t 2 /nobreak >nul & start http://localhost:8080"
.venv\Scripts\python.exe -m uvicorn forgecad.app.server:app --host 127.0.0.1 --port 8080
pause
