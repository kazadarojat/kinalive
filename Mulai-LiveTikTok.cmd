@echo off
rem ============================================================
rem  Kinalive - Live Realtime (satu klik)
rem    1. VoiceLive (VCClient headless) : mik -> suara diubah LANGSUNG
rem       (RVC) -> CABLE Input / speaker. TANPA LLM, TANPA TTS.
rem    2. FaceLive  (Deep-Live-Cam)     : kamera -> tracking wajah +
rem       filter face swap realtime (Async swap, mirror, FPS).
rem    3. OBS Studio                    : capture + stream ke TikTok LIVE.
rem  Opsi tambahan diteruskan ke tools\kinalive_realtime.py, mis.:
rem    --no-obs   --no-face   --open-ui   --backend directml
rem    --mic "Nama Mic"   --out "CABLE Input"
rem ============================================================
title Kinalive - Live Realtime
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [X] .venv belum ada. Siapkan dulu environment Python Kinalive.
  pause
  exit /b 1
)
set "PYTHONUTF8=1"

".venv\Scripts\python.exe" "tools\kinalive_realtime.py" start %*
if errorlevel 1 (
  echo.
  echo [!] Ada komponen yang gagal disiapkan. Baca pesan di atas.
  echo     Log: logs\vcclient-realtime.log dan logs\facelive-realtime.log
  pause
  exit /b 1
)

echo.
echo  Ringkasan:
echo    Suara : mik -^> VoiceLive (RVC) -^> CABLE Input / speaker  [tanpa LLM/TTS]
echo    Wajah : FaceLive - pilih wajah + kamera, klik "Langsung"
echo    OBS   : Window Capture jendela "Live Preview"; Audio = CABLE Output
echo            (atau Desktop Audio bila belum pasang VB-Cable).
echo    Stop  : jalankan Berhenti-LiveRealtime.cmd
echo.
pause
