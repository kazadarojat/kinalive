# Kinalive — Host Digital untuk Livestream

Kinalive adalah proyek turunan (fork lokal) dari [cyber-xiaoya-live](https://github.com/cyber-xiaoya/cyber-xiaoya-live) edisi komponen, disesuaikan untuk kebutuhan sendiri: bahasa Indonesia, persona **Kina**, suara Indonesia gratis, dan LLM gratis lewat Ollama di laptop.

- Rendering & lip-sync: **Vidu S2** (cloud, `/live/s_avatar/component`)
- LLM: **Ollama lokal** (`qwen2.5:3b`) lewat endpoint OpenAI-compatible
- TTS: **edge-tts** (Microsoft online, gratis, tanpa API key) — suara `id-ID-GadisNeural` / `id-ID-ArdiNeural`
- Bridge lokal: **FastAPI** di `http://127.0.0.1:8795`
- Halaman panggung: `http://127.0.0.1:8795/stage` (UI sudah berbahasa Indonesia)

> Proyek ini tetap berlisensi **AGPL-3.0** (lihat `LICENSE`). Atribusi ke proyek asal dan ketentuan merek ada di `NOTICE`. Dokumentasi asli (bahasa Mandarin) disimpan di `README-upstream.md`.

**Situs dokumentasi (GitHub Pages):** https://kazadarojat.github.io/kinalive/ — landing page + panduan statis (folder `docs/`, di-deploy otomatis oleh `.github/workflows/pages.yml`). Halaman statis ini tidak menjalankan backend; bridge, FaceLive, dan VoiceLive tetap berjalan lokal di laptop.

## Alur kerja

```
Browser (/stage)  →  Bridge lokal (:8795)  →  Vidu cloud (render avatar + lip-sync)
                        │
                        ├─ LLM (Ollama 127.0.0.1:11434/v1, streaming)
                        ├─ TTS (edge-tts) → PCM 24kHz mono
                        └─ kirim audio + perintah aksi ke Vidu
```

1. Kamu mengetik di /stage (atau komentar/aksi masuk).
2. Bridge memanggil LLM streaming, memecah per kalimat, lalu TTS per kalimat.
3. Audio PCM dikirim ke Vidu; Vidu merender Kina berbicara di RTC.
4. Video RTC tampil di halaman /stage.

## Yang sudah disesuaikan untuk Kinalive

| Bagian | Isi |
|---|---|
| Persona | `personas/kina.json` — Kina, host digital Indonesia, gaya bicara santai & kalimat pendek |
| Preset suara | `voices/kina` (GadisNeural), `voices/kina_ceria` (lebih cepat & ceria), `voices/ardi` (ArdiNeural) |
| LLM | `llm.provider = ollama`, `llm.model = qwen2.5:3b`, `llm.base_url = http://127.0.0.1:11434/v1`, `llm.key_file = key.txt` (isinya bebas, mis. `ollama`) |
| TTS | `tts.provider = edge`, `tts.voice = kina`, `tts.voices_dir = voices` |
| UI | `stage/index.html` diterjemahkan ke bahasa Indonesia (judul, tombol, pengaturan, toast) |
| Launcher | `Mulai-Kinalive.cmd` (bridge), `Mulai-FaceLive.cmd`, `Mulai-VoiceLive.cmd`, `Mulai-LiveTikTok.cmd` |
| ffmpeg | ditemukan otomatis di `C:\ffmpeg\bin\ffmpeg.exe` (tanpa perlu masuk PATH) |
| FaceLive | `facelive/` — Deep-Live-Cam (face swap realtime dari 1 foto, backend DirectML) |
| VoiceLive | `voicelive/` — VCClient v3 (ubah suara sendiri ke model RVC v2, realtime) |
| Live realtime | `tools/kinalive_realtime.py` — satu klik: suara diubah **langsung** (mik → RVC → CABLE/speaker, tanpa LLM/TTS) + FaceLive tracking/filter (Async swap, mirror, FPS) + OBS |

## Prasyarat di laptop ini

- Python environment sudah ada di `.venv` (dependensi dari `requirements.txt`).
- ffmpeg/ffprobe ada di `C:\ffmpeg\bin\`.
- Ollama terpasang dan model sudah diunduh: `ollama pull qwen2.5:3b`.
- Koneksi internet (untuk edge-tts dan Vidu).
- Akun Vidu dengan API key `vda_...` dan saldo kredit cukup (1 kredit/detik, minimal 45 kredit untuk mulai sesi).

## Cara menjalankan

1. Pastikan Ollama jalan (biasanya otomatis setelah login Windows):
   ```bash
   ollama list
   ```
2. Jalankan bridge:
   - klik dua kali `Mulai-Kinalive.cmd`, atau
   ```bash
   .venv\Scripts\python.exe -m src.main
   ```
   Browser default akan terbuka ke `http://127.0.0.1:8795/stage`.
   Tambahkan `--no-browser` jika tidak ingin browser terbuka otomatis.

3. Di halaman /stage:
   - Buka **⚙ Pengaturan**, isi **Vidu API Key** (atau tempel di `config.json → vidu.api_key`), simpan.
   - Unggah gambar avatar satu orang (≤20 MB) lewat **⬆ Unggah gambar buat avatar**, lalu klik **Aktifkan**.
   - Klik **Mulai terhubung** untuk memulai sesi.

> Tanpa API key Vidu yang valid, tombol **Mulai terhubung** tidak akan menghasilkan sesi. Bagian lain (UI, TTS, persona, LLM, playlist, narasi) tetap bisa diuji.

## Konfigurasi utama (`config.json`)

- `vidu.api_key` — key `vda_...`; bisa juga lewat UI Pengaturan (disimpan lokal, tidak ikut git).
- `vidu.host` — `api.vidu.cn`.
- `llm.base_url` / `llm.model` — endpoint OpenAI-compatible. Untuk Ollama: `http://127.0.0.1:11434/v1`, model `qwen2.5:3b`.
- `llm.persona` — `kina` (file di `personas/kina.json`).
- `tts.provider` — `edge`; `tts.voice` — nama folder di `voices/`.
- `tts.voices_dir` — `voices`.

Ganti suara/LLM lain bisa lewat UI Pengaturan atau edit `config.json` lalu restart bridge.

## LLM gratis lainnya (opsional)

Kalau ingin jawaban lebih pintar dan tidak mau menarik model besar:

- **DeepSeek API** (ada kuota gratis/berbayar murah): `base_url: https://api.deepseek.com`, isi key di `key.txt`.
- **SiliconFlow**: untuk LLM atau CosyVoice2 (kloning suara, `tts.provider = siliconflow`).

## Mode Live TikTok (wajah + suara realtime)

Pipeline "filter Douyin" khusus TikTok, semuanya di folder ini. **Tidak memakai LLM maupun TTS** — suara kamu diubah langsung dari mikrofon, wajah ditracking lalu difilter (face swap) per frame:

```
Mik  ─► VoiceLive (RVC / VCClient)  ──langsung──►  CABLE Input / speaker ─► OBS
Kamera ─► FaceLive (tracking + face swap/filter) ─► jendela "Live Preview" ─► OBS 1080x1920 30fps → TikTok LIVE
```

Bandingkan dengan jalur **Host AI Kina** (`/stage`): jalur itu memang memakai LLM + TTS + avatar cloud Vidu. Kalau kamu ingin live dengan wajah & suara kamu sendiri yang diubah realtime, pakai jalur Live Realtime ini.

> Mau lihat langsung cara kerjanya lewat situs? Buka https://kazadarojat.github.io/kinalive/#live-tiktok

### 1. Siapkan bahan (lokal, tidak masuk git)

- **Wajah**: 1 foto JPG/PNG jelas, menghadap depan → taruh di `assets\local\face\`. Wajah referensi Kina yang sudah disiapkan: `assets\local\face\kina_face.png`.
- **Suara**: model RVC v2 (`.pth`, opsional `.index`) → taruh di `assets\local\voice\`, atau upload lewat tombol **Upload model** di VoiceLive. Belum punya model? Launcher realtime otomatis mengunduh model contoh **つくよみちゃん** (55 MB, sekali saja). Model contoh punya ketentuan penggunaan sendiri — untuk live komersial, pakai model milikmu atau yang sudah berizin.
- Pakai wajah dan suara milik sendiri (atau yang sudah memberi izin).

### 2. Jalankan (satu klik, realtime otomatis)

Klik dua kali **`Mulai-LiveTikTok.cmd`**. Launcher memanggil `tools\kinalive_realtime.py start` yang otomatis:

1. menyalakan server VoiceLive headless di `http://127.0.0.1:18888`;
2. memilih/mengunduh model suara (atau mengunggah `.pth` dari `assets\local\voice\`);
3. mengatur backend suara **CPU** (default; aman untuk RTX 2050 4 GB karena tidak rebutan VRAM dengan FaceLive DirectML), **tuning low-latency otomatis** (8 thread, chunk 60 ms, crossfade 10 ms → total ±165 ms; turun otomatis ke chunk 80 ms bila CPU sempat overrun), dan rute **mik → speaker / CABLE Input** langsung tanpa TTS/LLM;
4. menyalakan konversi suara lalu membuka **FaceLive** (tracking tiap 50 ms + filter, Async swap, mirror, FPS overlay, deteksi 320) dan **OBS**.

Tunggu ±30 detik agar jendela FaceLive siap (pemuatan model pertama). Cek status kapan saja:

```bash
.venv\Scripts\python.exe tools\kinalive_realtime.py status
```

Opsi berguna (bisa diteruskan lewat `Mulai-LiveTikTok.cmd --opsi`):

- `--open-ui` — buka UI VoiceLive di browser untuk atur pitch/model/device;
- `--backend directml` — coba GPU untuk voice (fallback otomatis ke CPU bila gagal);
- `--mic "Nama Mic"` / `--out "CABLE Input"` — pilih perangkat berdasarkan kata kunci;
- `--import path\model.pth` — unggah model RVC tertentu;
- `--voice-chunk 0.08` / `--voice-threads 8` / `--no-tune` — ubah tuning latensi suara (default: 0.06 s / 8 thread / otomatis);
- `--no-obs`, `--no-face`, `--no-voice` — jalankan sebagian saja.

Untuk berhenti: **`Berhenti-LiveRealtime.cmd`** (tambahkan `--all` untuk menutup OBS juga).

### 3. FaceLive — tracking + filter wajah

1. **Pilih wajah** → pilih foto referensi dari `assets\local\face\`.
2. **Pilih kamera** (0).
3. Opsional: **Petakan wajah** (multi-orang), **Mouth Mask**, **Forehead**.
4. Klik **Langsung** → jendela **`Live Preview`** muncul. Ini output realtime-nya; biarkan terbuka (OBS akan capture jendela ini).
5. Sudah aktif otomatis dari launcher: **Async swap** (swap di latar agar preview mulus), **mirror**, **color correction** (warna wajah menyatu), **Show FPS**, capture 640×480, deteksi `--det-size 320`. Tracking wajah (deteksi + landmark) berjalan tiap ±50 ms (`KINALIVE_FACE_TRACK_MS`), posisi wajah mengikuti tiap frame, dan antrean frame hanya 1 agar tidak menumpuk.

Catatan performa: **jangan aktifkan Face Enhancer** (GFPGAN/GPEN) saat live. Kalau kamera mendukung, naikkan resolusi capture di **Live Settings** ke 720p (FPS bisa turun). Untuk wajah lebih tajam saat offline, enhancer boleh dipakai.

### 4. VoiceLive (opsional / manual)

Launcher realtime sudah mengatur VoiceLive. Kalau ingin mengubah manual, buka UI-nya (`--open-ui`) atau klik `Mulai-VoiceLive.cmd`:

1. **Advanced settings** → backend: **CPU** (default realtime: 8 thread, chunk 60 ms, crossfade 10 ms, total ±165 ms) atau **DirectML** bila CPU sibuk.
2. Pilih model `.pth` (RVC v2), input = **mikrofon asli**, output = **CABLE Input (VB-Audio Virtual Cable)** (atau speaker).
3. Nyalakan tombol convert. Bila ingin mengubah manual, pakai `--no-tune` agar launcher tidak menimpa setelan UI.

Routing audio: pasang **VB-Audio Virtual Cable** — paketnya ada di `voicelive\drivers\VBCABLE_Driver_Pack46\`; klik kanan **`VBCABLE_Setup_x64.exe` → Run as administrator**, lalu restart PC. Setelah itu:
- VoiceLive output → `CABLE Input`
- OBS **Audio Input Capture** → `CABLE Output`

Kalau belum mau pasang virtual cable: biarkan output ke **speaker** (default otomatis), lalu di OBS pakai **Audio Output Capture / Desktop Audio** dari speaker tersebut. Terdengar echo? Kecilkan volume speaker atau pakai headset saat testing.

### 5. OBS Studio (sudah terpasang: `C:\Program Files\obs-studio`)

1. **Settings → Video**: Base (canvas) 1080×1920, Output 1080×1920, FPS 30.
2. **Settings → Audio**: Sample rate 48 kHz.
3. **Settings → Output → Streaming**: encoder H.264 (NVENC) atau x264, bitrate **4000–6000 Kbps**, keyframe interval 2 s, audio AAC 160 kbps. Pastikan upload internet ≥ 5–10 Mbps.
4. Sumber:
   - **Window Capture** → jendela `Live Preview` (output wajah realtime; panel kontrolnya berjudul `Deep-Live-Cam 2.2 GitHub Edition`), lalu crop area videonya (Alt+drag) supaya penuh layar vertikal. Bisa juga tambah `Start Virtual Camera` di OBS bila perlu virtual cam.
   - **Audio Input Capture** → `CABLE Output (VB-Audio Virtual Cable)`; kalau belum pasang virtual cable, pakai **Audio Output Capture / Desktop Audio** dari speaker.
5. Stream ke TikTok (pilih salah satu):
   - **TikTok LIVE Studio (desktop)** — paling lolos syarat: di LIVE Studio pilih kamera **OBS Virtual Camera** dan mikrofon **CABLE Output**.
   - **Stream key di OBS** — jika akun dapat stream key dari TikTok (Settings → Stream → Custom: server URL + stream key TikTok), langsung **Start Streaming** dari OBS.

### 6. Aturan TikTok (wajib)

- Aktifkan label **AI-generated content** dan tampilkan badge AI di layar selama live; face swap + voice conversion termasuk konten AIGC.
- Jangan menyamar sebagai orang lain; wajah/suara orang lain butuh izin.
- Akun 18+, dan fitur LIVE (LIVE Studio / stream key) tergantung syarat akun & wilayah — cek di aplikasi TikTok.

### 7. Tips laptop ini (RTX 2050 4 GB)

- Tutup aplikasi GPU lain sebelum live (Brave banyak tab, VTube Studio) — VRAM 4 GB cepat penuh.
- Jalur realtime otomatis membagi beban: **suara di CPU** (8 thread, chunk 60 ms, proses ±40 ms → total ±165 ms) dan **FaceLive di GPU DirectML** — tidak rebutan VRAM.
- Kalau CPU dipakai aplikasi lain dan suara sempat putus-putus, `status` menampilkan peringatan `overrun`; turunkan beban dengan `--voice-chunk 0.08` (launcher juga fallback otomatis saat start).
- Di FaceLive: **jangan aktifkan Face Enhancer** (GFPGAN/GPEN) saat live; pilih resolusi capture 480p/720p; deteksi `--det-size 320` untuk lebih cepat.
- Untuk hasil wajah lebih tajam saat offline (bukan live), Face Enhancer boleh dipakai.

## Pemecahan masalah

- **TTS gagal / audio kosong** — butuh internet untuk edge-tts; cek juga ffmpeg ada di `C:\ffmpeg\bin`.
- **LLM tidak menjawab** — pastikan `ollama list` menampilkan `qwen2.5:3b` dan Ollama berjalan di port 11434.
- **Suara/`voices` tidak muncul** — pastikan folder `voices/<nama>/edge.json` ada.
- **Bridge tidak mau start** — jalankan manual di terminal dari folder proyek:
  ```bash
  .venv\Scripts\python.exe -m src.main --no-browser
  ```
- **FaceLive lambat saat pertama mulai (±15–35 detik) / FPS rendah** — pemuatan model pertama memang lama (normal). Untuk FPS: tutup aplikasi GPU lain, jangan aktifkan Face Enhancer saat live, turunkan resolusi capture di Live Settings. Cek log `logs\facelive-realtime.log`.
- **FaceLive error `ValueError: numpy.dtype size changed`** — wheel insightface prebuilt memuat cython face3d yang hanya cocok numpy 1.x; `facelive\venv\Lib\site-packages\insightface\app\__init__.py` sudah dipatch agar `mask_renderer` dilewati. Jika venv dibuat ulang, terapkan patch yang sama (atau install numpy 1.x tidak disarankan karena Deep-Live-Cam butuh numpy 2.x).
- **VoiceLive tidak menemukan model bersama** — cek `%APPDATA%\vcclient\shared\` harus ada `hubert_base.pt` dan `rmvpe.pt`.
- **Jalur live realtime (suara langsung, tanpa LLM/TTS)** — cek dengan `.venv\Scripts\python.exe tools\kinalive_realtime.py status`; log di `logs\vcclient-realtime.log` dan `logs\facelive-realtime.log`; hentikan lewat `Berhenti-LiveRealtime.cmd` (`--all` ikut menutup OBS).
- **VoiceLive DirectML diam di "loading"** — default suara memakai **CPU** (sudah realtime: total ±165 ms). `--backend directml` hanya opsi; bila gagal, orkestrator kembali ke CPU otomatis.
- **Ingin latensi suara lebih rendah / lebih aman** — tuning otomatis memakai 8 thread CPU, chunk 60 ms, crossfade 10 ms, dan turun ke chunk 80 ms bila CPU overrun saat start. Setelan manual: `--voice-chunk 0.07` (lebih aman) atau `--voice-threads 8`; `--no-tune` memakai setelan UI apa adanya. Patch lokal FaceLive (`facelive/modules/ui.py`): interval tracking `KINALIVE_FACE_TRACK_MS` (default 50 ms) dan antrean frame 1 — jika FaceLive diinstal ulang, terapkan patch yang sama.
- **Model suara belum ada** — orkestrator mengunduh contoh つくよみちゃん sekali saja; untuk model sendiri, taruh `.pth` di `assets\local\voice\` atau jalankan `Mulai-LiveTikTok.cmd --import path\model.pth`.
- **`CABLE Input` tidak ditemukan** — pasang VB-Audio Virtual Cable (admin + restart); sementara itu output suara otomatis ke speaker dan OBS pakai Desktop Audio.
- **Kesehatan sistem** — jalankan:
  ```bash
  set PYTHONUTF8=1 && .venv\Scripts\python.exe tools\selfcheck.py
  ```

## Struktur singkat

```
Kinalive/
├─ Mulai-Kinalive.cmd        Launcher bridge (avatar Vidu + Kina)
├─ Mulai-FaceLive.cmd        Launcher face swap realtime (DirectML)
├─ Mulai-VoiceLive.cmd       Launcher voice changer (VCClient v3)
├─ Mulai-LiveTikTok.cmd      Launcher realtime satu klik (voice + face + OBS)
├─ Berhenti-LiveRealtime.cmd Penghenti voice/face/server (--all ikut OBS)
├─ config.json               Konfigurasi lokal (tidak masuk git)
├─ key.txt                   Key LLM (tidak masuk git)
├─ personas/kina.json        Persona Kina
├─ voices/{kina,kina_ceria,ardi}/edge.json
├─ stage/index.html          Halaman panggung (UI Indonesia)
├─ src/                      Bridge FastAPI, LLM, TTS, engine
├─ tools/                    dm-aliases, selfcheck, kinalive_realtime.py, dll
├─ facelive/                 Deep-Live-Cam + venv + models (lokal, tidak masuk git)
├─ voicelive/                VCClient v3.0.2 (lokal, tidak masuk git)
├─ assets/local/face/        Foto wajah referensi kamu (lokal)
├─ assets/local/voice/       Model RVC .pth kamu (lokal)
├─ docs/                     Situs GitHub Pages (index.html + .nojekyll)
├─ .github/workflows/        Workflow deploy GitHub Pages
├─ LICENSE / NOTICE          Wajib dipertahankan (AGPL-3.0)
└─ README-upstream.md        Dokumentasi asli proyek hulu
```

## Kredit

Berdasarkan [cyber-xiaoya-live](https://github.com/cyber-xiaoya/cyber-xiaoya-live) oleh 天工开帧 / AI少女宇宙计划组. Kode sumber berlisensi GNU AGPL-3.0; lihat `LICENSE` dan `NOTICE` untuk ketentuan merek dan materi yang tidak tercakup AGPL.

Komponen live tambahan (lokal, tidak masuk git):
- [Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam) — lisensi AGPL-3.0 (lihat `facelive/LICENSE`).
- [VCClient / voice-changer](https://github.com/w-okada/voice-changer) v3.0.2 — lisensi MIT (lihat `voicelive/vcclient-3.0.2-windows-x86_64/LICENSE.txt`). Model suara RVC mengikuti ketentuan masing-masing.
