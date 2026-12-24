# Kinalive — All-in-One Live Voice Changer & Live Face/Body Changer

Kinalive adalah satu aplikasi desktop untuk live realtime dengan **dua fitur inti**:

1. **Live Voice Changer** — mikrofon diubah langsung dengan model RVC (VCClient/VoiceLive) tanpa perantara.
2. **Live Face/Body Changer** — kamera diubah realtime: bentuk tubuh diubah (pinggang, lengan, paha/betis, panjang kaki), wajah diganti mengikuti gerakan, dan warna/tekstur rambut depan menyesuaikan foto sumber, lalu langsung dikirim ke live.

Tidak perlu OBS. Aplikasi punya pratinjau sendiri dan mengirim video + audio ke RTMP lewat FFmpeg.

```
Kamera ─► MediaPipe Pose + segmentasi ─► warp tubuh ─┐
        └► MediaPipe Face + rambut + InSwapper (async DML) ─┴► pratinjau ─► FFmpeg (H.264/AAC) ─► RTMP TikTok/IG/YouTube
Mik    ─► VoiceLive (RVC, chunk 80 ms) ─► CABLE Input / speaker ─► (opsional) audio CABLE Output ─► FFmpeg
```

## Jalankan satu klik

Klik dua kali **`Mulai-Kinalive.cmd`**. Launcher menjalankan `tools\kinalive_app.py` memakai Python venv FaceLive (`facelive\venv\Scripts\python.exe`).

Saat pertama dibuka:

- Kamera **tidak** menyala otomatis. Pilih kamera di daftar **Kamera** (mis. HD Webcam, VTubeStudioCam, OBS Virtual Camera), lalu tekan **Mulai Kamera**. Tombol **Segarkan** mencari ulang perangkat; pilihan disimpan berdasarkan nama sehingga tetap benar walau urutan kamera berubah.
- **Cahaya** (aktif secara default) mencerahkan bayangan gelap dan mengurangi bising sebelum tracking dan face swap, sehingga wajah tetap jelas di ruangan redup; frame yang sudah terang dibiarkan apa adanya.
- Model pose tubuh dimuat sekali (±1–2 detik).
- Model wajah dimuat **di latar belakang** (±10–15 detik saat pertama kali karena InsightFace + model swap); pratinjau dan ubah bentuk tubuh sudah berjalan selama proses ini. Saat mulai ulang kamera di sesi yang sama, model sumber memakai cache dan jauh lebih cepat (<1 detik).

## Pemilihan kamera dan kestabilan gambar

- Daftar kamera diambil dari perangkat DirectShow (lewat `ffmpeg -list_devices`); bila tidak tersedia, aplikasi memeriksa indeks kamera secara langsung.
- Wajah dilacak tiap ±33 ms lalu dihaluskan dengan filter **One Euro**: getaran kecil saat kepala diam diredam, tetapi gerakan cepat tetap diikuti. Statistik warna swap dan ponih juga dirata-ratakan antar frame agar tidak berkedip.
- Pose tubuh dihaluskan berlapis (filter One Euro pada inferensi + interpolasi antar frame), sehingga medan warp tidak melonjak tiap 80 ms.
- Daftar kamera dan tombol Segarkan dinonaktifkan saat kamera menyala; hentikan kamera dulu untuk mengganti perangkat.

## Perbaikan delay dan patah-patah (akar masalah)

- **Kamera tidak lagi memblokir pipeline**: pembacaan `cap.read()` yang lambat dipindah ke thread `Kinalive.Camera` (`CameraGrabber`). Pipeline selalu mengambil frame **terbaru**; frame lama yang menumpuk di buffer kamera/driver dibuang, bukan diproses berurutan.
- **Inferensi pose tidak lagi membuat frame tersendat**: MediaPipe Pose berjalan di worker `Kinalive.BodyInfer` dengan satu slot frame terbaru (`async_infer=True`). Warp tubuh tetap di thread utama, memakai pose terakhir yang dihaluskan `BodyStabilizer`.
- **Swap wajah dan rambut lebih ringan**: komposit kontur memakai `cv2.blendLinear` pada ROI Face Oval, refine memakai ROI yang sama, dan pencocokan warna rambut menghitung LAB langsung dengan cache statistik target + blur mask yang diperkecil. Hasil tetap sama, waktu proses turun kira-kira setengahnya.
- **Pratinjau UI tidak menumpuk**: pipeline hanya menyimpan frame RGB terbaru; GUI mengambilnya lewat timer 30 ms. Bila GUI sempat sibuk, frame yang tertunda diganti frame terbaru sehingga tidak ada antrean yang membuat tampilan tertinggal.
- **Encoder tidak merebut CPU**: FFmpeg `libx264` dibatasi thread-nya (default 2–4, bisa diatur lewat `KINALIVE_X264_THREADS`) agar RVC dan MediaPipe tetap dapat CPU.
- **DirectML gagal tidak menggantung**: bila start DirectML mengembalikan HTTP 200 tetapi engine berakhir `error` (termasuk OOM), atau start melempar error, `ensure_voice` otomatis berpindah ke CPU dan mencatat alasannya. Konversi lama dengan backend berbeda, chunk, atau thread berbeda dihentikan dulu lalu dimulai ulang dengan setelan baru (tidak ada PATCH setelan saat audio live).
- **Chunk suara aman 80 ms + restart bersih sekali**: VCClient membangun ulang engine setiap kali `chunk_sec`, `threads`, atau `backend` di-PATCH. Karena itu watchdog tidak lagi mengubah chunk saat konversi berjalan. Default aplikasi kini 80 ms (margin proses ±42 ms terhadap batas waktu), setelan lama 60 ms dimigrasikan sekali ke 80 ms, dan pilihan 60/70 ms yang terbukti kewalahan (overrun, drop, atau `proc_ms` melewati 84% chunk) memicu **satu kali stop → mulai ulang bersih di 80 ms**, lalu UI memperbarui pilihan chunk dan menampilkan "Chunk dinaikkan otomatis ke 80 ms...". Bila 60 ms dipilih dan langsung kewalahan saat start, `ensure_voice` juga memeriksa 2,5 detik pertama dan restart sekali ke 80 ms sebelum live dimulai.
- **Model wajah lama dibersihkan**: saat foto sumber diganti, engine/tracker lama ditutup sebelum model baru dipakai agar tidak bocor memori/VRAM. Model face swapper dimuat sekali di thread latar sebelum status "Face swap siap" muncul; bila DirectML gagal memuat (mis. VRAM penuh), aplikasi otomatis beralih ke CPU dan mencatat alasannya. Menekan "Pakai Wajah Kina" atau memilih foto yang sama tidak memicu muat ulang.

## Tiga tab utama

### 1. Tubuh & Wajah

- **Pinggang / Lengan / Paha & betis / Panjang kaki** — slider 0–100%. Default: 30 / 15 / 12 / 5.
- **Reset bentuk** — kembalikan semua slider ke 0.
- **Ganti wajah realtime** — aktif/nonaktif face swap.
- **Pilih foto...** dan **Pakai Kina** — pilih foto wajah sumber. Default `assets\local\face\kina_face.png`.
- **Ubah rambut ikut foto (poni)** — selaraskan warna dan tekstur ponih/rambut depan target mengikuti rambut foto sumber; aktif hanya saat face swap aktif.
- **Kepekatan rambut** — slider 0–100% untuk mengatur kekuatan penyesuaian warna/tekstur rambut.
- **Jaga mulut asli** — slider 0–100% (default 0): mempertahankan bibir/mulut asli di atas hasil swap, setara *mouth mask* Deep-Live-Cam, memakai 20 titik bibir luar MediaPipe. 0% = swap penuh, 100% = mulut asli dipertahankan.
- **Area dahi** — slider 0–100% (default 100): tinggi gradasi dahi pada hasil swap, setara *forehead height* Deep-Live-Cam; garis alis dari landmark MediaPipe dipetakan ke landmark 68 milik FaceLive.
- **Kekuatan swap** — slider 0–100% (default 100): opacity hasil swap terhadap frame asli, setara *opacity* Deep-Live-Cam; 0% menonaktifkan swap dan rambut.
- Status di bawah pratinjau menampilkan FPS, resolusi, status pose tubuh, waktu proses, dan status wajah.

Cara kerja singkat: sebelum tracking, `enhance_low_light` (adaptif, ±10 ms di 640x480) mengangkat bayangan pada kanal luminosity kamera dengan bilateral filter + gamma + CLAHE halus, tanpa menyentuh frame yang sudah terang. MediaPipe Pose Landmarker (33 titik + mask segmentasi) diukur menjadi sumbu tubuh dan radius; pose dihaluskan dengan filter One Euro lalu diinterpolasi antar frame agar tidak bergetar; medan perpindahan diterapkan dengan `cv2.remap` di grid 160 px. Wajah dilacak MediaPipe Face Landmarker 478 titik tiap ±33 ms (termasuk titik alis), dihaluskan dengan FaceStabilizer (One Euro), lalu pusat iris (2 mata), ujung hidung, dan sudut mulut dipakai sebagai 5 titik alignment, ditambah 36 titik Face Oval untuk membatasi hasil swap tepat di kontur wajah dengan tepi lembut (tanpa erode, sehingga tidak ada cincin kulit atau garis dagu ganda). InSwapper berjalan async di DirectML, hanya memproses crop terbaru; sebelum hasil pertama siap, frame tidak ditempeli rambut dan status menunjukkan "menyiapkan swap...". Hasil swap dihaluskan (bilateral pada luminance), diselaraskan warnanya dengan tone kulit target, dipertajam, tanpa mencampur grain kamera gelap; statistiknya dirata-ratakan antar frame agar tidak berkedip. Untuk rambut, MediaPipe Hair Segmenter mengekstrak ponih dari foto sumber sekali saat foto dimuat; kulit terang dan area mata sumber dibuang. Poni sumber tidak ditempel utuh (yang selalu tampak seperti wig); yang dipindahkan adalah warna, gradasi terang, dan detail helai ke piksel rambut gelap target di atas garis alis, sementara kulit, dahi, dan mata dibiarkan utuh. Pelacakan wajah dan pose berjalan di CPU agar tidak berebut VRAM dengan swap GPU.

### 2. Suara

- **Model suara** — pilih model RVC terpasang; **Segarkan** memuat daftar dari server VoiceLive; **Impor .pth...** mengunggah model baru dari `assets\local\voice\` atau lokasi lain. Bila ada file `.index` dengan nama sama di samping `.pth`, index otomatis terdeteksi dan ikut diunggah ke endpoint indeks VCClient; **Impor .index...** mengunggah index secara manual untuk model terpilih. Informasi di bawah pilihan model menampilkan metadata dan status index/karakter tersimpan.
- **Nada** — -24..+24 semitone (pitch shift RVC).
- **Index** — 0–100% untuk indeks retrieval model (index ratio); hanya berpengaruh bila model punya `.index`.
- **Proteksi** — 0–100% (0% = proteksi mati seperti `protect=0.5` di VCClient, 100% = proteksi maksimum) untuk menjaga konsonan/artikulasi asli.
- **Konteks** — 400–1000 ms konteks inferensi (default 400 ms untuk latensi rendah).
- **Gain masuk / keluar** — -12..+12 dB.
- Setiap model menyimpan **profil karakter** sendiri (nada, index, proteksi, konteks, gain); memilih model memuat kembali profilnya dan memulai konversi menerapkan profil itu. Nilai tuning ditulis ulang secara deterministik ke server saat mulai, sehingga sisa nilai lama di VCClient (mis. pitch/gain ekstrem) tidak terbawa.
- **Backend** — CPU (disarankan, hemat GPU) atau DirectML (opsional). Bila DirectML gagal saat start — termasuk OOM yang baru muncul setelah HTTP 200 — aplikasi otomatis fallback ke CPU dan menampilkan alasannya di log.
- **Chunk suara** — 80 ms (disarankan, default; paling mulus saat kamera, efek wajah, dan live aktif bersamaan) atau 60 ms (tercepat, hanya untuk CPU yang longgar). Bila 60 ms kewalahan, watchdog melakukan satu kali restart bersih ke 80 ms (tanpa PATCH live yang memutus audio berulang); setelah itu tidak ada restart otomatis lagi agar suara tidak terputus. Bila 80 ms pun overrun, status menyarankan mengurangi beban CPU lain.
- **Thread CPU** — 8 default untuk laptop ini.
- **Mulai Suara / Stop Suara** — menyalakan server VCClient headless jika belum jalan, memilih model, mengatur tuning low-latency (crossfade 10 ms, SOLA 10 ms), menerapkan presisi/default F0 dan gain, lalu memulai konversi. Bila konversi sudah berjalan dengan setelan sama, aplikasi tidak mengubah apa pun; bila setelan atau tuning berubah, konversi lama dihentikan dulu baru dimulai ulang dengan setelan baru. Status menampilkan latensi total, proses, overrun/drop, ringkasan karakter aktif (`nada`, `index`, `proteksi`, `konteks`, `gain`), dan pemberitahuan bila chunk dinaikkan otomatis.

Tanpa VB-Cable, hasil suara keluar ke speaker. Untuk live, pasang VB-Cable (installer di `voicelive\drivers\VBCABLE_Driver_Pack46\`; klik kanan `VBCABLE_Setup_x64.exe` → Run as administrator, restart PC). Aplikasi otomatis memilih **CABLE Input** sebagai output suara.

### 3. Live

- **URL RTMP** — alamat server ingest (mis. `rtmp://.../live`).
- **Stream key** — bermode password, hanya di memori; **tidak** ditulis ke pengaturan dan tidak pernah dicetak ke log. URL yang disimpan ke pengaturan hanya skema + host.
- **Ukuran video** — 9:16 `720x1280` (disarankan) atau `1080x1920`; rasio kamera 4:3 diubah ke kanvas vertikal dengan latar blur. Pilihan **Sesuai kamera** menjaga rasio asli.
- **Bitrate video** — 1500–8000 kbps (default 4500; 4000–6000 cocok untuk 720p/1080p vertikal).
- **Sertakan audio dari perangkat** — mengambil suara dari `CABLE Output (VB-Audio Virtual Cable)` lewat FFmpeg dshow. Bila VB-Cable belum terpasang, matikan opsi ini agar live tetap jalan tanpa audio.
- **Mulai Live / Stop Live** — hanya aktif setelah kamera menyala. FFmpeg meng-encode H.264 `veryfast/zerolatency`, yuv420p, GOP 2 detik, AAC 160 kbps 48 kHz stereo. Thread `libx264` dibatasi (default 2–4; ubah lewat `KINALIVE_X264_THREADS`) dan writer hanya memakai frame terbaru agar encoder tidak membebani suara/pose.

## Alur live TikTok / IG / YouTube (tanpa OBS)

1. Pasang VB-Cable untuk audio (sekali saja, lalu restart).
2. Buka **`Mulai-Kinalive.cmd`**.
3. Tab **Suara** → **Segarkan** → pilih model → **Mulai Suara**. Pastikan status menunjukkan rute `Mic -> CABLE Input` dan latensi total.
4. Tab **Tubuh & Wajah** → atur slider → pilih foto wajah → **Mulai Kamera**.
5. Tab **Live** → tempel URL RTMP dan stream key dari platform → pilih `720x1280` → pastikan perangkat audio `CABLE Output` → **Mulai Live**.
6. Bila selesai, tekan **Stop Live**, lalu **Stop Suara**, lalu tutup aplikasi (kamera, live, konversi suara, dan server yang dinyalakan aplikasi akan dimatikan).

Aturan platform yang wajib dipatuhi:

- Tandai konten sebagai **AI-generated** dan tampilkan keterangannya selama live.
- Jangan menyamar sebagai orang lain; wajah dan suara orang lain membutuhkan izin.
- Ikuti syarat akun, usia, dan wilayah untuk akses LIVE.

## Riset proyek open source fullbody changer

Sebelum membangun fitur tubuh, proyek open source berikut ditinjau. Tidak ada yang cocok menjadi aplikasi all-in-one realtime di laptop RTX 2050 4 GB tanpa OBS:

| Proyek | Lisensi | Pendekatan | Catatan |
| --- | --- | --- | --- |
| `asd841018/body_reshape` | tanpa lisensi | MediaPipe Pose + segmentasi + warp GL/NumPy, InSwapper opsional | Blueprint teknis paling dekat; tanpa lisensi, tidak disalin |
| `18818474455/body-slimming-demo` | MIT (kode sendiri) | BodyPix/Canvas, 17 keypoint, segmentasi | Demo foto, Node 22+ |
| `Liu888-NB/DBSCAN-Based-Portrait-and-Character-Warping` | MIT | MediaPipe pose + dlib + DBSCAN | Olah gambar/karakter offline |
| `SysAdminDoc/FaceSlim` | MIT | MediaPipe face landmarks | Hanya wajah, bukan tubuh |
| `ZaiqiangWu/RTV` | non-komersial | Try-on pakaian dengan ROMP/detectron2 | RTX 3060+, Linux/conda, overlay baju bukan pengganti tubuh |
| `JianqiangRen/FlowBasedBodyReshaping` | tanpa lisensi | Riset CVPR 2022 | Offline, bukan realtime |
| `Wan-Video/Wan2.2` (Wan2.2-Animate-14B) | Apache-2.0 | Difusi video generatif untuk animasi/penggantian tubuh | Berat, butuh VRAM kelas 12 GB+, tidak realtime di 4 GB |
| `arraypress/swift-body-reshape`, `bebebus/live-beauty-sdk` | MIT / Android | SDK iOS/Android | Tidak cocok untuk Windows desktop |

Kesimpulan: jalur yang layak adalah **reshape tubuh 2D berbasis pose + segmentasi yang ditulis sendiri** (tanpa menyalin kode tanpa lisensi), dipadukan dengan pelacakan wajah MediaPipe + InSwapper, RVC, dan streaming FFmpeg dalam satu aplikasi.

## Kesetaraan fitur dengan Deep-Live-Cam dan w-okada voice-changer

Kinalive menutup fitur live utama kedua proyek acuan, dan menambahkan hal yang tidak dimiliki keduanya untuk alur live solo tanpa OBS:

| Kemampuan | Deep-Live-Cam | Kinalive |
| --- | --- | --- |
| Face swap realtime 1 wajah (InSwapper, DirectML/CPU fallback) | Ya | Ya, async + fallback CPU otomatis |
| Jaga area mulut asli (*mouth mask*) | Ya (106 landmark) | Ya (20 titik bibir luar MediaPipe, slider 0–100%) |
| Tinggi dahi (*forehead height*) | Ya | Ya (garis alis MediaPipe → landmark 68, slider 0–100%) |
| Kekuatan swap (*opacity*) | Ya | Ya (slider 0–100%) |
| Kontur wajah lembut + koreksi tone LAB + penajam | Sebagian | Ya (Face Oval 36 titik, `blendLinear`, LAB, bilateral, tanpa grain) |
| Penyesuaian rambut | Tidak | Ya (Hair Segmenter + transfer warna/tekstur ponih) |
| Ubah bentuk tubuh (pinggang/lengan/kaki) | Tidak | Ya (MediaPipe Pose + warp `cv2.remap`) |
| Banyak wajah / pemetaan wajah | Ya | Tidak (fokus live solo 4 GB VRAM) |
| Mode offline gambar/video | Ya | Tidak (fokus live realtime) |
| Enhancer GFPGAN/CodeFormer | Ya (opsional) | Tidak (dampak VRAM besar; diganti tone/refine/contour) |
| Streaming langsung tanpa OBS | Tidak | Ya (RTMP H.264/AAC + audio VB-Cable) |
| Penstabilan gerakan | Sebagian | Ya (One Euro untuk wajah, alis, mulut, dan pose) |

| Kemampuan suara | w-okada voice-changer | Kinalive |
| --- | --- | --- |
| Konversi RVC realtime | Ya | Ya (VCClient v3 headless, chunk aman 80 ms) |
| Pitch / index / protect / context / gain | Ya (GUI lengkap) | Ya (slider/input di tab Suara, profil per model) |
| Presisi & mode F0 | Ya | Ya (default/fp32/fp16, rolling/full lewat API) |
| Unggah model + index | Ya | Ya (`.pth` + deteksi otomatis `.index` pendamping, impor `.index` manual) |
| Backend DirectML dengan fallback CPU | Ya | Ya (fallback otomatis + alasan di log saat OOM/error) |
| Profil tuning per model | Manual/global | Ya (otomatis tersimpan per model, ditulis ulang deterministik saat mulai) |
| Watchdog anti patah-patah | Tidak ada khusus | Ya (satu restart bersih ke 80 ms, tanpa PATCH live) |
| Semua backend/model non-RVC (Beatrice, dll.) | Ya | Tidak (hanya RVC lewat VCClient v3) |

## Batasan yang perlu diketahui

- **Fullbody di sini adalah ubah bentuk 2D**, bukan penggantian tubuh generatif (difusi video). Latar, tas, atau benda dekat tubuh bisa ikut melengkung bila slider terlalu kuat. Gunakan gerakan tenang dan pastikan tubuh terlihat penuh.
- Penggantian tubuh generatif realtime belum layak di 4 GB VRAM; model seperti Wan2.2-Animate butuh GPU besar dan berjalan offline.
- Face swap membutuhkan foto dengan satu wajah jelas; hanya satu wajah yang dilacak. Pemuatan pertama InsightFace lambat (±10 detik) dan berjalan di latar belakang. Mode banyak wajah/pemetaan wajah, olah gambar/video offline, dan enhancer GFPGAN/CodeFormer dari Deep-Live-Cam sengaja tidak disertakan karena fokus live solo di VRAM 4 GB; kualitas wajah dijaga lewat Face Oval, koreksi tone LAB, penajam, kontrol dahi/mulut/opacity, dan One Euro.
- **Suara** hanya RVC lewat server VCClient v3 headless (bukan GUI lengkap w-okada). Backend/model non-RVC (mis. Beatrice) dan antarmuka pengaturan lanjutan di luar yang diekspos tab Suara belum tersedia; tuning yang tersedia (nada, index, proteksi, konteks, gain, presisi/F0) diterapkan lewat REST API dan disimpan per model.
- **Ubah rambut** menyesuaikan warna dan tekstur ponih/rambut depan target mengikuti rambut foto sumber (bukan mengganti seluruh mahkota rambut atau menempel potongan rambut). Hiasan kepala dan kerah baju di foto sumber dipotong lewat jendela elips di area dahi; kulit terang dan area mata sumber disaring. Penyesuaian hanya mengenai piksel rambut gelap di atas garis alis, sehingga kulit, dahi, dan mata tidak ikut berubah; pudar sebelum alis mencegah rambut menutupi mata. Hasil paling bersih bila warna rambut foto sumber mirip rambut asli; kurangi slider Kepekatan rambut atau matikan opsi rambut bila terlihat kurang cocok.
- Audio live membutuhkan loopback virtual (VB-Cable). Tanpa itu, konversi suara hanya keluar ke speaker dan live harus tanpa audio.
- Stream key tidak pernah ditulis ke disk; URL disimpan hanya skema + host.

## Pengaturan dan log

- Pengaturan aplikasi: `.cache/kinalive-app.json` (lokasi dapat diganti lewat env `KINALIVE_APP_SETTINGS`). Stream key tidak disimpan.
- Log suara: `logs\vcclient-realtime.log`.
- Status suara saat aplikasi tidak terbuka: `python tools\kinalive_realtime.py status` (opsional, warisan CLI).
- Variabel lingkungan tuning: `KINALIVE_BODY_MS` (default 80), `KINALIVE_FACE_TRACK_MS` (default 33), `KINALIVE_X264_THREADS` (batas thread encoder; default 2–4), `KINALIVE_FFMPEG` (lokasi ffmpeg).

## Struktur proyek

```
Kinalive/
├─ Mulai-Kinalive.cmd          Launcher utama aplikasi all-in-one (tanpa OBS)
├─ tools/kinalive_app.py       Aplikasi PySide6: pratinjau, tab Tubuh & Wajah, Suara, Live
├─ tools/kinalive_body.py      MediaPipe Pose + segmentasi + warp tubuh
├─ tools/kinalive_face.py      MediaPipe Face + Hair Segmenter + InSwapper async (via FaceLive)
├─ tools/kinalive_stabilize.py Filter One Euro untuk menstabilkan landmark
├─ tools/kinalive_visual.py    Pipeline kamera -> tubuh -> wajah/rambut -> pratinjau/stream
├─ tools/kinalive_voice.py     Layanan suara realtime (VCClient/RVC)
├─ tools/kinalive_stream.py    Streaming FFmpeg RTMP (video + audio dshow)
├─ tools/kinalive_realtime.py  Orkestrator suara/CLI (dipakai layanan suara)
├─ tools/selfcheck.py          Cek mandiri offline
├─ tests/                      95 tes unit (tubuh async, wajah, kontur, rambut, pencahayaan, stabilizer, kamera async, fallback suara, fallback swapper, chunk aman + restart bersih, migrasi setelan, tuning suara + index + profil, paritas wajah (mulut/dahi/opacity), stream, UI offscreen)
├─ assets/local/models/pose/   pose_landmarker_lite.task (diunduh otomatis, lokal)
├─ assets/local/models/face/   face_landmarker.task + hair_segmenter.tflite (diunduh otomatis, lokal)
├─ assets/local/face/          kina_face.png (foto wajah referensi, lokal)
├─ assets/local/voice/         Model RVC .pth (lokal)
├─ facelive/                   Deep-Live-Cam + venv + model swap (lokal, tidak masuk git)
├─ voicelive/                  VCClient v3.0.2 + driver VB-Cable (lokal, tidak masuk git)
├─ Mulai-LiveTikTok.cmd, Mulai-FaceLive.cmd, Mulai-VoiceLive.cmd, Berhenti-LiveRealtime.cmd
│                              Launcher/CLI lama (opsional, tidak dipakai aplikasi utama)
├─ logs/                       Log runtime (tidak masuk git)
├─ LICENSE / NOTICE            Wajib dipertahankan (AGPL-3.0)
```

Model pose/wajah/rambut diunduh sekali dari penyimpanan MediaPipe (Google) bila belum ada; tanpa Internet, salin berkas `.task` dan `.tflite` ke folder di atas.

## Tes dan pemeriksaan

```bat
facelive\venv\Scripts\python.exe -m unittest discover -s tests -v
python tools\selfcheck.py
```

- Tes unit mencakup warp pinggang/panjang kaki, worker pose async, parser landmark wajah, kontur/rambut, kontrol paritas wajah (jaga mulut, area dahi, kekuatan swap), komposisi frame 9:16, perintah FFmpeg + batas thread x264, streaming FLV lokal, `CameraGrabber` (frame terbaru, error, stop), fallback DirectML→CPU (suara dan model swapper wajah), chunk suara aman 80 ms + restart bersih, tuning suara (nada/index/proteksi/konteks/gain), unggah index pendamping, profil tuning per model, koalesensi pratinjau, migrasi setelan lama, dan smoke test UI offscreen (`QT_QPA_PLATFORM=offscreen` diatur otomatis oleh tes).
- `selfcheck.py` memeriksa berkas inti, launcher, orkestrator, modul aplikasi, kontrol paritas wajah/suara, ketersediaan model lokal, dan kebersihan bahasa (109 pemeriksaan).

## Performa di laptop ini (RTX 2050 4 GB, 16 thread)

- Uji pipeline penuh dengan kamera palsu 30 fps (tubuh + wajah + rambut + reshape aktif): **30,1 fps** stabil; jarak antar frame p50 33,5 ms, p95 47,1 ms, maksimum 52,3 ms; `body_ms` 2–3 ms, pelacakan wajah ±10 ms.
- Pemuatan pertama wajah ±14 detik di latar belakang; mulai ulang kamera di sesi yang sama jauh lebih cepat karena cache model sumber.
- Uji kamera asli di laptop ini belum representatif: saat pengujian kamera mengirim frame hampir hitam dengan ritme ±1 fps (indikasi penutup privasi/driver kamera), sehingga batas 30 fps belum dapat diverifikasi dari kamera fisik. Dengan kamera yang mengirim 25–30 fps, pipeline tidak lagi menjadi leher botol.
- Suara: latensi total ±177 ms (chunk 80 ms, proses ±42 ms) dengan model contoh pada CPU 8 thread. Chunk 60 ms bisa ±157 ms tetapi hanya menyisakan margin ±5 ms terhadap puncak proses; saat kamera/efek/live aktif bersamaan, 80 ms jauh lebih tahan terhadap lonjakan CPU.
- Tutup aplikasi GPU lain sebelum live. Suara di CPU, swap wajah di GPU DirectML, pose/wajah tracking di CPU.

## Pemecahan masalah

- **Kamera tidak dapat dibuka** — tutup aplikasi lain yang memakai kamera, tekan **Segarkan** di daftar Kamera lalu pilih perangkat lain (mis. HD Webcam atau OBS Virtual Camera).
- **Pratinjau sangat lambat (±1 fps) atau hitam** — periksa penutup privasi kamera laptop, izin kamera Windows, dan apakah aplikasi lain sedang memakai kamera. Cek dengan aplikasi Kamera bawaan Windows; bila di sana juga 1 fps/hitam, masalah ada di perangkat/driver, bukan Kinalive.
- **Wajah tidak terdeteksi / swap tidak muncul** — pastikan hanya satu wajah dan foto sumber jelas; aktifkan **Cahaya** bila ruangan gelap; tunggu log "Face swap siap; tracking + swap aktif". Bila wajah hasil swap terlihat pucat/kurang jelas, periksa pencahayaan dan posisi kamera.
- **FPS rendah** — tutup aplikasi berat, turunkan resolusi kamera ke 640x480, naikkan `KINALIVE_BODY_MS` (mis. 100) atau `KINALIVE_FACE_TRACK_MS` (mis. 80), dan batasi encoder dengan `KINALIVE_X264_THREADS=2`.
- **Live gagal karena perangkat audio** — VB-Cable belum terpasang atau nama perangkat berbeda; matikan "Sertakan audio" atau sesuaikan nama perangkat.
- **FFmpeg tidak ditemukan** — pasang di `C:\ffmpeg\bin\ffmpeg.exe` atau atur env `KINALIVE_FFMPEG`.
- **Suara patah-patah / overrun** — default sudah 80 ms dan tidak ada perubahan chunk saat audio live. Bila memilih 60 ms lalu CPU kewalahan, aplikasi restart bersih sekali ke 80 ms (status menampilkan "Chunk dinaikkan otomatis ke 80 ms"). Bila di 80 ms masih muncul peringatan overrun, tutup aplikasi berat lain (browser, VTube Studio, encoder lain), pastikan backend CPU bila DirectML tidak stabil, dan periksa log `logs\vcclient-realtime.log` (baris `engine building` menandakan rebuild; log juga mencatat alasan fallback DirectML→CPU).
- **Model wajah/pose/rambut gagal diunduh** — unduh manual dari URL MediaPipe (lihat `tools/kinalive_face.py` dan `tools/kinalive_body.py`) ke `assets\local\models\`. Jika model rambut tidak tersedia, face swap tetap berjalan tanpa ubah rambut dan log menampilkan "Ubah rambut tidak tersedia".
- **DirectML error saat swap** — pastikan `facelive\modules\face_analyser.py` tetap memakai detektor CPU saat DML aktif (sudah dipatch di folder lokal). Bila log menyebut `DirectML gagal memuat model` lalu `Face swap berjalan di CPU`, VRAM sedang penuh/terpakai aplikasi lain (OBS, VTube Studio, browser); tutup aplikasi GPU lain lalu mulai ulang kamera agar kembali ke DirectML. Status "Face swap siap" kini hanya muncul setelah model swapper benar-benar termuat.

## Lisensi dan komponen pihak ketiga

Kode sumber Kinalive berlisensi GNU AGPL-3.0; lihat `LICENSE` dan `NOTICE`. Atribusi riwayat awal dipertahankan di `NOTICE`, tetapi Kinalive bukan bagian resmi dan tidak bergantung pada proyek lain.

Komponen pihak ketiga (lokal, tidak masuk git):

- [Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam) — AGPL-3.0 (`facelive/LICENSE`); model InSwapper mengikuti ketentuan masing-masing.
- [VCClient / voice-changer](https://github.com/w-okada/voice-changer) v3.0.2 — MIT (`voicelive/.../LICENSE.txt`); model RVC mengikuti ketentuan masing-masing.
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) — Apache-2.0 (paket Python + model Pose Landmarker, Face Landmarker, dan Hair Segmenter dari penyimpanan MediaPipe).
