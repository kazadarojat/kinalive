@echo off
rem ============================================================
rem  Kinalive - VoiceLive (VCClient v3)
rem  Ubah suara sendiri jadi suara RVC (.pth) secara realtime.
rem  Diaktifkan lewat "Advanced settings" -> backend DirectML/CPU.
rem ============================================================
title Kinalive - VoiceLive
cd /d "%~dp0voicelive\vcclient-3.0.2-windows-x86_64"

if not exist "vcclient-app.exe" (
  echo [X] vcclient-app.exe tidak ditemukan.
  pause
  exit /b 1
)

start "" "%~dp0voicelive\vcclient-3.0.2-windows-x86_64\vcclient-app.exe"

rem Fallback / mode server saja (buka di browser):
if /i "%~1"=="server" (
  start "VCClient Server" "%~dp0voicelive\vcclient-3.0.2-windows-x86_64\vcclient-server.exe" --port 18888
  timeout /t 2 /nobreak >nul
  start "" "http://127.0.0.1:18888/"
)
exit /b 0
