@echo off
rem ============================================================
rem  Kinalive - Satu klik untuk semua:
rem    1. FaceLive  (wajah realtime)  -> video lewat OBS
rem    2. VoiceLive (suara realtime)  -> audio lewat VB-Audio Cable
rem    3. OBS Studio                  -> capture + stream ke TikTok LIVE
rem ============================================================
title Kinalive - Live TikTok
cd /d "%~dp0"

start "Kinalive - FaceLive" cmd /c "%~dp0Mulai-FaceLive.cmd"
timeout /t 2 /nobreak >nul
start "Kinalive - VoiceLive" cmd /c "%~dp0Mulai-VoiceLive.cmd"
timeout /t 2 /nobreak >nul

set "OBS=C:\Program Files\obs-studio\bin\64bit\obs64.exe"
if exist "%OBS%" (
  start "" /d "C:\Program Files\obs-studio\bin\64bit" "%OBS%"
) else (
  echo [!] OBS tidak ditemukan di "%OBS%". Buka OBS manual.
)

echo.
echo  Siap. Urutan pemakaian singkat:
echo    1. FaceLive : pilih gambar wajah referensi + kamera, klik "Live".
echo    2. VoiceLive: pilih model suara (.pth), set input/output device, nyalakan.
echo    3. OBS      : sumber = Window Capture jendela FaceLive + Audio Capture
echo                  dari VB-Audio Cable. Settings TikTok 1080x1920 30fps.
echo    Selengkapnya: README.md bagian "Live TikTok".
echo.
pause
