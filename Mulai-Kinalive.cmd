@echo off
rem ============================================================
rem  Kinalive launcher
rem  Bridge (FastAPI :8795) + opens the browser to the stage page.
rem ============================================================
title Kinalive
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [X] venv python not found: %PY%
  echo     Create it first:
  echo       python -m venv .venv
  echo       .venv\Scripts\python.exe -m pip install -r requirements.txt
  pause
  exit /b 1
)

"%PY%" -m src.main %*

set "RC=%errorlevel%"
echo.
echo   [exit code %RC%]
pause
exit /b %RC%
