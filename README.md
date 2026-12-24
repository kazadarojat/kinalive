# Kinalive — Live Voice Changer & Live Face/Body Changer

Kinalive adalah proyek live realtime mandiri dengan **dua fitur inti**:

1. **Live Voice Changer** — mikrofon diubah langsung dengan model RVC (VCClient/VoiceLive) tanpa perantara.
2. **Live Face/Body Changer** — kamera diubah secara realtime dengan tracking dan filter visual (FaceLive/Deep-Live-Cam): wajah mengikuti gerakan tiap frame, tubuh tetap ter-frame rapi untuk live vertikal.

```
Mik    ─► VoiceLive (RVC, chunk 60 ms) ──────────────► CABLE Input / speaker ─► OBS
Kamera ─► FaceLive (tracking 33 ms + swap async) ───► jendela "Live Preview" ─► OBS 1080x1920 30fps → TikTok LIVE
```

## Prasyarat di laptop ini

Semua komponen lokal sudah terpasang di folder proyek (tidak masuk git):

- `facelive/` — Deep-Live-Cam + `venv` + model `inswapper_128_fp16.onnx` (DirectML/GPU).
- `voicelive/vcclient-3.0.2-windows-x86_64/` — VCClient v3.0.2 headless + UI.
- `assets/local/face/` — foto wajah referensi, Kina: `assets/local/face/kina_face.png`.
- `assets/local/voice/` — model suara RVC `.pth` milikmu (opsional; bila kosong launcher memakai model contoh Tsukuyomi-chan).
- `ffmpeg` di `C:\ffmpeg\bin`, OBS Studio di `C:\Program Files\obs-studio`, Python 3 di PATH.
- VB-Audio Virtual Cable (opsional, disarankan): installer ada di `voicelive\drivers\VBCABLE_Driver_Pack46\` — klik kanan `VBCABLE_Setup_x64.exe` → Run as administrator, lalu restart PC.

Pakai wajah dan suara milik sendiri, atau yang sudah memberi izin.

## Jalankan satu klik

Klik dua kali **`Mulai-LiveTikTok.cmd`**. Launcher memanggil `python tools\kinalive_realtime.py start` yang otomatis:

1. Menyalakan server VoiceLive headless di `http://127.0.0.1:18888`.
2. Memilih model suara terpasang, atau mengunggah `.pth` dari `assets\local\voice\`, atau mengunduh model contoh sekali saja.
3. Mengatur suara **CPU 8 thread, chunk 60 ms, crossfade 10 ms, SOLA 10 ms** (total ±165 ms; turun otomatis ke chunk 80 ms bila CPU overrun saat start) dan rute **mik → speaker / CABLE Input**.
4. Mengatur FaceLive: **Async swap**, mirror, color correction, FPS overlay, capture **640x480**, deteksi **320**, tracking tiap **33 ms**, antrean frame 1.
5. Membuka FaceLive dan OBS.

Tunggu ±15–35 detik agar model FaceLive selesai dimuat, lalu di FaceLive pilih wajah (`kina_face.png`), pilih kamera, dan klik **Langsung**. Jendela **Live Preview** adalah output yang di-capture OBS.

Cek status dan latensi kapan saja:

```bat
python tools\kinalive_realtime.py status
```

Berhenti:

- **`Berhenti-LiveRealtime.cmd`** — menghentikan konversi suara, FaceLive, dan server VoiceLive.
- **`Berhenti-LiveRealtime.cmd --all`** — sekaligus menutup OBS.

### Opsi launcher

Opsi diteruskan lewat `Mulai-LiveTikTok.cmd --opsi`:

- `--open-ui` — buka UI VoiceLive di browser untuk pitch/model/perangkat.
- `--backend directml` — coba GPU untuk suara (otomatis kembali ke CPU bila gagal).
- `--mic "Nama Mic"` / `--out "CABLE Input"` — pilih perangkat berdasarkan kata kunci.
- `--import path\model.pth` — unggah model RVC tertentu.
- `--voice-chunk 0.08` / `--voice-threads 8` / `--no-tune` — ubah tuning latensi suara.
- `--face-det 160|320|640` — ukuran deteksi wajah.
- `--no-obs`, `--no-face`, `--no-voice` — jalankan sebagian saja.

## 2. Live Face/Body Changer (FaceLive)

- **Wajah**: pilih foto referensi di **Pilih wajah** (`assets\local\face\`).
- **Kamera**: pilih kamera (0), lalu klik **Langsung**.
- Aktif otomatis dari launcher: **Async swap** (inferensi swap berjalan di thread terpisah, hanya memproses frame terbaru), **mirror**, **color correction**, **Show FPS**.
- Tracking wajah (deteksi + keypoint) berjalan tiap **33 ms** (`KINALIVE_FACE_TRACK_MS`, default 33) sehingga pada kamera 30 fps posisi wajah diperbarui tiap frame. Posisi dan skala wajah diterapkan ke frame terkini; antrean capture dan hasil masing-masing hanya 1 frame agar tidak ada penumpukan delay.
- **Jangan aktifkan Face Enhancer** (GFPGAN/GPEN) saat live — berat dan menurunkan FPS. Untuk hasil lebih tajam saat offline, enhancer boleh dipakai.
- Di mesin ini tracking memakai **CPU 320** (deteksi ±14 ms saat idle) dan swap memakai **GPU DirectML** (±30–40 ms). Pemisahan ini menghindari error DirectML pada deteksi 160/320 sekaligus membuat swap tidak berebut GPU dengan detektor.
- `Mulai-FaceLive.cmd` menjalankan FaceLive mandiri dengan tuning yang sama.

## 1. Live Voice Changer (VoiceLive)

Launcher sudah mengatur VoiceLive. Untuk mengubah manual, jalankan `Mulai-VoiceLive.cmd` atau `Mulai-LiveTikTok.cmd --open-ui --no-tune`:

1. **Advanced settings** → backend **CPU** (8 thread, chunk 60 ms) atau **DirectML** bila CPU sibuk.
2. Pilih model `.pth` (RVC v2), input = **mikrofon asli**, output = **CABLE Input** (atau speaker).
3. Nyalakan konversi.

Routing audio:

- Dengan VB-Cable: VoiceLive output → **CABLE Input**; OBS **Audio Input Capture** → **CABLE Output**.
- Tanpa VB-Cable: output otomatis ke **speaker**; di OBS pakai **Audio Output Capture / Desktop Audio**. Kecilkan speaker atau pakai headset agar tidak echo saat testing.

Kalau `status` menampilkan `overrun` atau `input_drop`, pakai `--voice-chunk 0.08` atau `--voice-chunk 0.07` untuk lebih aman.

## OBS Studio dan TikTok LIVE

1. **Settings → Video**: Base dan Output **1080x1920**, FPS **30**.
2. **Settings → Audio**: sample rate **48 kHz**.
3. **Settings → Output → Streaming**: encoder H.264 (NVENC) atau x264, bitrate **4000–6000 Kbps**, keyframe 2 s, audio AAC 160 kbps. Upload internet minimal 5–10 Mbps.
4. Sumber:
   - **Window Capture** → jendela **`Live Preview`**, crop area video (Alt+drag) agar memenuhi layar vertikal.
   - **Audio Input Capture** → `CABLE Output (VB-Audio Virtual Cable)` atau **Audio Output Capture / Desktop Audio**.
5. Stream: TikTok LIVE Studio (pilih **OBS Virtual Camera** + **CABLE Output**) atau Stream key TikTok di OBS.

Aturan TikTok yang wajib:

- Aktifkan label **AI-generated content** dan tampilkan badge AI di layar selama live.
- Jangan menyamar sebagai orang lain; wajah/suara orang lain butuh izin.
- Akun 18+, dan akses LIVE mengikuti syarat akun dan wilayah.

## Tips latensi laptop ini (RTX 2050 4 GB)

- Tutup aplikasi GPU lain sebelum live (browser banyak tab, VTube Studio). VRAM 4 GB cepat penuh.
- Suara di **CPU** (8 thread) dan FaceLive di **GPU DirectML** supaya tidak rebutan VRAM.
- FaceLive: capture 640x480, deteksi 320, jangan aktifkan Face Enhancer; biarkan jendela **Live Preview** tetap terbuka.
- Kalau CPU dipakai aplikasi lain, cek `python tools\kinalive_realtime.py status`; turunkan voice chunk ke 0.08.
- Nilai default yang dipakai: `KINALIVE_FACE_TRACK_MS=33`, chunk suara 0.06 s, crossfade/SOLA 0.01 s, 8 thread.

## Pemecahan masalah

- **FaceLive error `Reshape_223` / DirectML** — model deteksi RetinaFace gagal di DirectML untuk ukuran 160/320. Patch lokal `facelive\modules\face_analyser.py` menjalankan detektor di CPU saat provider DML aktif. Jika `facelive` diinstal ulang, terapkan patch yang sama (detektor CPU, swap tetap DML).
- **FaceLive lambat saat pertama mulai / FPS rendah** — pemuatan model pertama memang lama. Untuk FPS: tutup aplikasi GPU lain, jangan aktifkan Face Enhancer, cek log `logs\facelive-realtime.log`.
- **FaceLive error `ValueError: numpy.dtype size changed`** — `facelive\venv\Lib\site-packages\insightface\app\__init__.py` sudah dipatch agar `mask_renderer` dilewati. Terapkan patch yang sama bila venv dibuat ulang.
- **VoiceLive tidak menemukan model bersama** — pastikan `%APPDATA%\vcclient\shared\` berisi `hubert_base.pt` dan `rmvpe.pt`.
- **Model suara belum ada** — taruh `.pth` di `assets\local\voice\`, pakai `--import path\model.pth`, atau biarkan launcher mengunduh contoh Tsukuyomi-chan sekali saja.
- **`CABLE Input` tidak ada** — pasang VB-Cable (admin + restart); sementara itu suara otomatis ke speaker dan OBS memakai Desktop Audio.
- **Suara DirectML diam di loading** — default suara memakai CPU; `--backend directml` hanya opsional dan otomatis fallback ke CPU.
- **Log** — `logs\vcclient-realtime.log` dan `logs\facelive-realtime.log`.

## Struktur proyek

```
Kinalive/
├─ Mulai-LiveTikTok.cmd        Launcher satu klik (suara + wajah + OBS)
├─ Mulai-FaceLive.cmd          Launcher FaceLive mandiri (DirectML)
├─ Mulai-VoiceLive.cmd         Launcher VoiceLive / UI VCClient
├─ Berhenti-LiveRealtime.cmd   Penghenti suara + wajah + server (--all ikut OBS)
├─ tools/kinalive_realtime.py  Orkestrator realtime + tuning latensi
├─ tools/selfcheck.py          Cek mandiri offline (tanpa Internet)
├─ facelive/                   Deep-Live-Cam + model + venv (lokal, tidak masuk git)
├─ voicelive/                  VCClient v3.0.2 + driver VB-Cable (lokal, tidak masuk git)
├─ assets/local/face/          Foto wajah referensi (lokal)
├─ assets/local/voice/         Model RVC .pth (lokal)
├─ logs/                       Log runtime (tidak masuk git)
├─ LICENSE / NOTICE            Wajib dipertahankan (AGPL-3.0)
```

## Lisensi dan komponen pihak ketiga

Kinalive adalah proyek mandiri. Kode sumber berlisensi GNU AGPL-3.0; lihat `LICENSE` dan `NOTICE`. Atribusi lisensi dari riwayat awal proyek tetap dipertahankan di `NOTICE`, tetapi Kinalive bukan bagian resmi dan tidak bergantung pada proyek lain.

Komponen live (lokal, tidak masuk git):

- [Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam) — AGPL-3.0 (lihat `facelive/LICENSE`).
- [VCClient / voice-changer](https://github.com/w-okada/voice-changer) v3.0.2 — MIT (lihat `voicelive/vcclient-3.0.2-windows-x86_64/LICENSE.txt`). Model suara RVC mengikuti ketentuan masing-masing.
