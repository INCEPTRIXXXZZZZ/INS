@echo off
REM IBVAP — One-command startup script for Windows
REM Installs dependencies and starts the FastAPI backend + dashboard

echo ============================================================
echo   IBVAP — Intelligent Border Video Analytics Platform
echo   Starting Phase 1...
echo ============================================================

cd /d "%~dp0.."

REM Use a project-local virtual environment. Prefer the Windows Python launcher.
set "IBVAP_PYTHON="
if exist ".venv\Scripts\python.exe" set "IBVAP_PYTHON=.venv\Scripts\python.exe"
if not defined IBVAP_PYTHON (
    py -3.12 --version >nul 2>&1 && set "IBVAP_PYTHON=py -3.12"
)
if not defined IBVAP_PYTHON (
    py -3.11 --version >nul 2>&1 && set "IBVAP_PYTHON=py -3.11"
)
if not defined IBVAP_PYTHON (
    if exist "%LocalAppData%\Programs\Python\Python312\python.exe" set "IBVAP_PYTHON=%LocalAppData%\Programs\Python\Python312\python.exe"
)
if not defined IBVAP_PYTHON (
    if exist "%LocalAppData%\Programs\Python\Python311\python.exe" set "IBVAP_PYTHON=%LocalAppData%\Programs\Python\Python311\python.exe"
)
if not defined IBVAP_PYTHON (
    python --version >nul 2>&1 && set "IBVAP_PYTHON=python"
)
if not defined IBVAP_PYTHON (
    echo [ERROR] Python 3.11 or 3.12 was not found.
    echo Install it from https://www.python.org/downloads/ and enable the Python Launcher.
    pause
    exit /b 1
)

REM Create the isolated environment once, then always use it.
if not exist ".venv\Scripts\python.exe" (
    echo [Setup] Creating .venv...
    %IBVAP_PYTHON% -m venv .venv
    if errorlevel 1 goto :failed
)
set "IBVAP_PYTHON=.venv\Scripts\python.exe"

REM Install dependencies
echo.
echo [Setup] Installing dependencies...
%IBVAP_PYTHON% -m pip install --upgrade pip --quiet
%IBVAP_PYTHON% -m pip install -r requirements.txt
if errorlevel 1 goto :failed

REM Copy .env if not exists
if not exist .env (
    echo [Setup] Creating .env from .env.example...
    copy .env.example .env
)

REM Create data directories
if not exist data\videos mkdir data\videos
if not exist outputs mkdir outputs
if not exist models mkdir models

REM Start the backend
echo.
echo [Start] Launching IBVAP backend...
echo [Start] Dashboard will be at: http://localhost:8000
echo.
%IBVAP_PYTHON% -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

pause
exit /b 0

:failed
echo.
echo [ERROR] Setup failed. Copy the error text above and send it to Codex.
pause
exit /b 1
