@echo off
rem ============================================================
rem  Kinalive - Live Realtime (satu klik)
rem    1. VoiceLive (VCClient headless) : mik -> suara diubah LANGSUNG
rem       (RVC, chunk 80 ms aman) -> CABLE Input / speaker.
rem    2. FaceLive  (Deep-Live-Cam)     : kamera -> tracking wajah tiap
rem       33 ms + filter face swap realtime -> jendela Live Preview.
rem    3. OBS Studio                    : capture + stream ke TikTok LIVE.
rem  Opsi tambahan diteruskan ke tools\kinalive_realtime.py, mis.:
rem    --no-obs   --no-face   --open-ui   --backend directml
rem    --mic "Nama Mic"   --out "CABLE Input"
rem ============================================================
title Kinalive - Live Realtime
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
  echo [X] Python tidak ditemukan di PATH.
  pause
  exit /b 1
)
set "PYTHONUTF8=1"
if not defined KINALIVE_FACE_TRACK_MS set "KINALIVE_FACE_TRACK_MS=33"

python "tools\kinalive_realtime.py" start %*
if errorlevel 1 (
  echo.
  echo [!] Ada komponen yang gagal disiapkan. Baca pesan di atas.
  echo     Log: logs\vcclient-realtime.log dan logs\facelive-realtime.log
  pause
  exit /b 1
)

echo.
echo  Ringkasan:
echo    Suara : mik -^> VoiceLive (RVC) -^> CABLE Input / speaker
echo    Wajah : FaceLive - pilih wajah + kamera, klik "Langsung"
echo    OBS   : Window Capture jendela "Live Preview"; Audio = CABLE Output
echo            (atau Desktop Audio bila belum pasang VB-Cable).
echo    Stop  : jalankan Berhenti-LiveRealtime.cmd
echo.
pause
