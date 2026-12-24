@echo off
rem ============================================================
rem  Kinalive - FaceLive (Deep-Live-Cam)
rem  Live face swap realtime -> preview window, capture di OBS.
rem  Backend: DirectML (RTX 2050 / GPU Direct3D 12 apa pun).
rem ============================================================
title Kinalive - FaceLive
cd /d "%~dp0facelive"

if not exist "C:\ffmpeg\bin\ffmpeg.exe" (
  echo [X] ffmpeg tidak ditemukan di C:\ffmpeg\bin\ffmpeg.exe
  pause
  exit /b 1
)
set "PATH=C:\ffmpeg\bin;%~dp0facelive;%PATH%"
set "PYTHONUTF8=1"
if not defined KINALIVE_FACE_TRACK_MS set "KINALIVE_FACE_TRACK_MS=33"

set "PY=%~dp0facelive\venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [X] venv facelive belum ada: %PY%
  pause
  exit /b 1
)

rem  --lang id      : UI bahasa Indonesia (locales\id.json)
rem  --live-resizable: jendela preview bisa diubah ukurannya
rem  --live-mirror   : tampilan kamera seperti cermin (mode filter)
rem  --det-size 320  : deteksi wajah lebih cepat untuk realtime
rem  --execution-provider dml : pakai GPU via DirectML
rem  Tracking wajah berjalan tiap 33 ms (KINALIVE_FACE_TRACK_MS), swap async,
rem  antrean frame 1 supaya tidak menumpuk.
echo  Wajah referensi Kina: %~dp0assets\local\face\kina_face.png
"%PY%" run.py --execution-provider dml --lang id --live-resizable --live-mirror --det-size 320 %*

set "RC=%errorlevel%"
echo.
echo   [exit code %RC%]
pause
exit /b %RC%
