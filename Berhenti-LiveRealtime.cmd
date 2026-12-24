@echo off
rem Menghentikan konversi suara realtime + FaceLive yang dibuka launcher.
rem Tambahkan --all untuk menutup OBS juga.
title Kinalive - Stop Live Realtime
cd /d "%~dp0"
set "PYTHONUTF8=1"
where python >nul 2>&1
if errorlevel 1 (
  echo [X] Python tidak ditemukan di PATH.
) else (
  python "tools\kinalive_realtime.py" stop %*
)
pause
