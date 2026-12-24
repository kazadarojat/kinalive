@echo off
rem ============================================================
rem  Kinalive - Fullbody + Voice Changer (all-in-one, tanpa OBS)
rem  Jalankan: klik dua kali berkas ini.
rem ============================================================
setlocal
cd /d "%~dp0"
title Kinalive - Fullbody + Voice Changer
set "PYTHONUTF8=1"
set "PY=%~dp0facelive\venv\Scripts\python.exe"

if not exist "%PY%" (
  echo [X] Python FaceLive tidak ditemukan: "%PY%"
  echo     Pastikan folder facelive\venv sudah terpasang.
  pause
  exit /b 1
)

"%PY%" "%~dp0tools\kinalive_app.py" %*
if errorlevel 1 (
  echo.
  echo [X] Kinalive berhenti dengan error. Lihat pesan di atas.
  pause
)
endlocal
