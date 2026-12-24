@echo off
rem Menghentikan konversi suara realtime + FaceLive yang dibuka launcher.
rem Tambahkan --all untuk menutup OBS juga.
title Kinalive - Stop Live Realtime
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" "tools\kinalive_realtime.py" stop %*
) else (
  echo [X] .venv tidak ditemukan.
)
pause
