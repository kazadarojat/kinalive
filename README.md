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

Pipeline "filter Douyin" khusus TikTok, semuanya di folder ini:

```
Kamera + Mic  →  FaceLive (wajah diganti, 1 foto)   ──video──┐
                 VoiceLive (suara diubah, model RVC) ─audio──┤→ OBS 1080x1920 30fps → TikTok LIVE
```

### 1. Siapkan bahan (lokal, tidak masuk git)

- **Wajah**: 1 foto JPG/PNG jelas, menghadap depan → taruh di `assets\local\face\`. Wajah referensi Kina yang sudah disiapkan: `assets\local\face\kina_face.png`.
- **Suara**: model RVC v2 (`.pth`, opsional `.index`) → taruh di `assets\local\voice\`, atau upload lewat tombol **Upload model** di VoiceLive. Belum punya model? Latih dari rekaman suara sendiri 10–30 menit (RVC v2, bisa di GPU 4 GB), atau pakai **Get samples** bawaan VoiceLive.
- Pakai wajah dan suara milik sendiri (atau yang sudah memberi izin).

### 2. Jalankan

- Klik dua kali **`Mulai-LiveTikTok.cmd`** → membuka FaceLive, VoiceLive, dan OBS sekaligus.
- Atau satu per satu: `Mulai-FaceLive.cmd`, `Mulai-VoiceLive.cmd`.
- Pertama kali VoiceLive jalan, ia mengunduh model bersama HuBERT + RMVPE (±360 MB) ke `%APPDATA%\vcclient`. Exe VCClient belum ditandatangani, jadi jika SmartScreen muncul pilih **More info → Run anyway**.

### 3. FaceLive (Deep-Live-Cam)

1. **Select a face** → pilih foto referensi dari `assets\local\face\`.
2. **Select a target** → pilih kamera (0).
3. Opsional: **Map faces** (kalau ada lebih dari satu orang di kamera), **Face Fader**, **Mouth Mask**, **Forehead**.
4. Centang/klik **Live** → jendela preview realtime muncul. Biarkan jendela ini terbuka (OBS akan capture jendela ini).
5. Di **Live Settings** bisa atur resolusi capture (480p/720p) dan **Show FPS**.

Catatan: UI FaceLive sudah berbahasa Indonesia (`--lang id`), backend GPU memakai **DirectML** (`--execution-provider dml`) karena CUDA + PyTorch cu132 terlalu besar untuk koneksi di laptop ini.

### 4. VoiceLive (VCClient v3)

1. **Advanced settings** → backend: **DirectML** (atau **CPU** kalau VRAM penuh).
2. Upload model `.pth` (RVC v2), pilih input device = **mikrofon asli**, output device = **CABLE Input (VB-Audio Virtual Cable)**.
3. Nyalakan tombol start/convert. Latensi sekitar 150–200 ms.

Routing audio: pasang dulu **VB-Audio Virtual Cable** — paketnya sudah diunduh di `voicelive\drivers\VBCABLE_Driver_Pack46\`; klik kanan **`VBCABLE_Setup_x64.exe` → Run as administrator**, lalu restart PC. Setelah itu:
- VoiceLive output → `CABLE Input`
- OBS **Audio Input Capture** (atau Desktop Audio) → `CABLE Output`

Kalau belum mau pasang virtual cable: VoiceLive output ke speaker (`Default`), dan OBS **Audio Output Capture** dari speaker tersebut.

### 5. OBS Studio (sudah terpasang: `C:\Program Files\obs-studio`)

1. **Settings → Video**: Base (canvas) 1080×1920, Output 1080×1920, FPS 30.
2. **Settings → Audio**: Sample rate 48 kHz.
3. **Settings → Output → Streaming**: encoder H.264 (NVENC) atau x264, bitrate **4000–6000 Kbps**, keyframe interval 2 s, audio AAC 160 kbps. Pastikan upload internet ≥ 5–10 Mbps.
4. Sumber:
   - **Window Capture** → jendela `Kinalive - FaceLive`, lalu crop area videonya (Alt+drag) supaya penuh layar vertikal. Bisa juga tambah `Start Virtual Camera` di OBS bila perlu virtual cam.
   - **Audio Input Capture** → `CABLE Output (VB-Audio Virtual Cable)`.
5. Stream ke TikTok (pilih salah satu):
   - **TikTok LIVE Studio (desktop)** — paling lolos syarat: di LIVE Studio pilih kamera **OBS Virtual Camera** dan mikrofon **CABLE Output**.
   - **Stream key di OBS** — jika akun dapat stream key dari TikTok (Settings → Stream → Custom: server URL + stream key TikTok), langsung **Start Streaming** dari OBS.

### 6. Aturan TikTok (wajib)

- Aktifkan label **AI-generated content** dan tampilkan badge AI di layar selama live; face swap + voice conversion termasuk konten AIGC.
- Jangan menyamar sebagai orang lain; wajah/suara orang lain butuh izin.
- Akun 18+, dan fitur LIVE (LIVE Studio / stream key) tergantung syarat akun & wilayah — cek di aplikasi TikTok.

### 7. Tips laptop ini (RTX 2050 4 GB)

- Tutup aplikasi GPU lain sebelum live (Brave banyak tab, VTube Studio) — VRAM 4 GB cepat penuh.
- Di FaceLive: **jangan aktifkan Face Enhancer** (GFPGAN/GPEN) saat live; pilih resolusi capture 480p/720p; opsional `--det-size 320` untuk lebih cepat.
- Urutan beban GPU: FaceLive DirectML + VoiceLive DirectML bisa berebut VRAM; kalau FPS turun, set VoiceLive ke backend **CPU**.
- Untuk hasil wajah lebih tajam saat offline (bukan live), Face Enhancer boleh dipakai.

## Pemecahan masalah

- **TTS gagal / audio kosong** — butuh internet untuk edge-tts; cek juga ffmpeg ada di `C:\ffmpeg\bin`.
- **LLM tidak menjawab** — pastikan `ollama list` menampilkan `qwen2.5:3b` dan Ollama berjalan di port 11434.
- **Suara/`voices` tidak muncul** — pastikan folder `voices/<nama>/edge.json` ada.
- **Bridge tidak mau start** — jalankan manual di terminal dari folder proyek:
  ```bash
  .venv\Scripts\python.exe -m src.main --no-browser
  ```
- **FaceLive lambat saat pertama mulai / FPS rendah** — pemuatan model pertama ±15 detik (normal). Untuk FPS: tutup aplikasi GPU lain, jangan aktifkan Face Enhancer saat live, turunkan resolusi capture di Live Settings.
- **FaceLive error `ValueError: numpy.dtype size changed`** — wheel insightface prebuilt memuat cython face3d yang hanya cocok numpy 1.x; `facelive\venv\Lib\site-packages\insightface\app\__init__.py` sudah dipatch agar `mask_renderer` dilewati. Jika venv dibuat ulang, terapkan patch yang sama (atau install numpy 1.x tidak disarankan karena Deep-Live-Cam butuh numpy 2.x).
- **VoiceLive tidak menemukan model bersama** — cek `%APPDATA%\vcclient\shared\` harus ada `hubert_base.pt` dan `rmvpe.pt`.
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
├─ Mulai-LiveTikTok.cmd      Launcher semua sekaligus + OBS
├─ config.json               Konfigurasi lokal (tidak masuk git)
├─ key.txt                   Key LLM (tidak masuk git)
├─ personas/kina.json        Persona Kina
├─ voices/{kina,kina_ceria,ardi}/edge.json
├─ stage/index.html          Halaman panggung (UI Indonesia)
├─ src/                      Bridge FastAPI, LLM, TTS, engine
├─ tools/                    dm-aliases, selfcheck, dll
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
