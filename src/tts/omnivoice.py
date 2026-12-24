"""Adaptasi koneksi langsung OmniVoice TTS (layanan residen WSL2) asli + perpustakaan preset timbre.

- Alamat mesin: **127.0.0.1:9877 prioritas** (diteruskan oleh localhost WSL2, jika tidak tersedia, akan langsung ditolak);
 Konfigurasi kedua tts.omnivoice_base(IP intranet WSL2, default http://192.168.1.244:9877——
 13-10-2026 Pengukuran aktual: Setelah WSL2 dimulai ulang, IP akan menjadi lubang hitam, dan dial-up akan hang selama puluhan detik); akhirnya
 D: Alamat yang direkam di \\speech-to-speech\\bridge-config.json; setelah melakukan panggilan, catat nilai yang tersedia ke _active_base
- Pustaka preset nada: Gunakan kembali konvensi direktori D:\\speech-to-speech\\voices (asalnya sama dengan Speech Bridge):
 Subfolder berisi design.json → omni-design (nada desain parametrik)
 Subfolder berisi ref_audio.* + tag omnivoice.txt → omni-clone (audio referensi klon)
 Hanya ref_audio.*(qwen3 default) → lewati (jembatan ini tidak memuat Qwen3)
- Panggilan: gradio_client (HTTP langsung, jika session_hash hilang, jadi 500, Anda harus menggunakan perpustakaan klien resmi)
- Output: OmniVoice asli 24kHz mono WAV → konversi terpadu ffmpeg ke PCM s16le/24k/mono
- Keamanan thread: grario_client tidak aman untuk thread → serial kunci global; sisi async menggunakan eksekutor tanpa memblokir loop acara

Hubungan dengan Pembacaan komentar live (DSH Voice Bridge): Kedua belah pihak memiliki **status timbre independen** dan hanya berbagi mesin yang mendasarinya——
Mereka tidak saling mengganggu; jika perselisihan mesin benar-benar terjadi, cukup buat instance OmniVoice terpisah untuk avatar digital dan ubah basisnya.
"""
from __future__ import annotations

import collections
import time

import asyncio
import json
import pathlib
import threading

from . import audio

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

# Parameter pengambilan sampel publik OmniVoice (asal yang sama dengan jembatan suara _synthesize_omnivoice)
DEFAULT_PARAMS = {"lang": "Chinese", "ns": 32, "gs": 2.0, "dn": True,
                  "sp": 1.0, "du": None, "pp": True, "po": True}


# ─────────────────────────── Perpustakaan preset suara ────────────────────────────

def scan_voices(voices_dir: str) -> dict[str, dict]:
    """Pindai direktori preset → {name: preset}. preset.kind: desain|klon."""
    out: dict[str, dict] = {}
    base = pathlib.Path(voices_dir)
    if not base.is_dir():
        return out
    for entry in sorted(base.iterdir()):
        if not entry.is_dir():
            continue
        name = entry.name
        design_file = entry / "design.json"
        omni_marker = entry / "omnivoice.txt"
        audio_file = next((f for f in entry.iterdir()
                           if f.is_file() and f.suffix.lower() in AUDIO_EXTS), None)
        ref_text_file = next((f for f in entry.iterdir()
                              if f.is_file() and f.name.lower() in ("ref_text.txt", "ref_text.text")),
                             None)
        if design_file.is_file():
            try:
                params = json.loads(design_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            label = str(params.pop("label", name))
            out[name] = {"name": name, "label": label, "kind": "design", "params": params}
        elif audio_file is not None and omni_marker.is_file():
            ref_text = ref_text_file.read_text(encoding="utf-8", errors="ignore").strip() \
                if ref_text_file is not None else ""
            # Label.txt opsional: Nama tampilan berbahasa Mandarin untuk halaman drop-down/kartu suara (default=nama direktori)
            label = name
            label_file = entry / "label.txt"
            if label_file.is_file():
                try:
                    label = label_file.read_text(encoding="utf-8", errors="ignore").strip() or name
                except Exception:                      # noqa: Kegagalan pembacaan tag BLE001 tidak akan mempengaruhi nada.
                    label = name
            out[name] = {"name": name, "label": label, "kind": "clone",
                         "ref_audio": str(audio_file), "ref_text": ref_text}
        # Hanya qwen3 default dari ref_audio: yang tidak digunakan di jembatan ini, lewati
    return out


# ────────────────────────── Mesin OmniVoice ────────────────────────────

class OmniVoiceTTS:
    def __init__(self, base: str, timeout_sec: float = 120):
        self.cfg_base = (base or "").rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self._client = None                    # gradien Klien singleton (malas)
        self._active_base = ""                 # Alamat sebenarnya dihubungi
        self._lock = threading.Lock()          # gradio_client tidak aman untuk thread
        self._loop_lock = asyncio.Lock()       # serial sisi asinkron
        # 29-10-2026 Pengawas memori video: waktu yang dibutuhkan untuk sintesis terbaru (md) + hitungan mulai ulang
        self.recent_ms = collections.deque(maxlen=12)
        self.restart_count = 0
        self.last_restart_at = 0.0
        self.fail_streak = 0          # Jumlah kegagalan sintesis berturut-turut (untuk pengawas)

    # ---- Resolusi alamat: Nilai konfigurasi → 127.0.0.1 → Nilai rekaman jembatan suara bridge-config.json ----

    def _candidate_bases(self) -> list[str]:
        """Urutan alamat calon: **127.0.0.1 terlebih dahulu**.
 Mengapa (pengujian aktual 2026-10-13): Setelah WSL2 dimulai ulang, IP internal akan berubah/tidak dapat dijangkau untuk sementara, dan IP internal dalam konfigurasi
 Ini akan menjadi lubang hitam TCP - dial-up akan memerlukan waktu puluhan detik untuk habis; 127.0.0.1 menggunakan penerusan localhost WSL,
 Jika tidak tersedia, itu adalah **penolakan seketika** (segera ganti ke kandidat berikutnya). Oleh karena itu, prioritas lokal diambil terlebih dahulu, dan nilai konfigurasi/nilai rekaman jembatan suara selalu diingat."""
        cands: list[str] = ["http://127.0.0.1:9877"]
        if self.cfg_base:
            cands.append(self.cfg_base)
        try:
            bc = json.loads(pathlib.Path(r"<Direktori Jembatan Suara>\bridge-config.json")
                            .read_text(encoding="utf-8"))
            b = str(((bc.get("omnivoice") or {}).get("base")) or "").rstrip("/")
            if b:
                cands.append(b)
        except Exception:
            pass
        seen, out = set(), []
        for c in cands:
            if c and c not in seen:
                seen.add(c)
                out.append(c)
        return out

    def _make_client(self, base: str):
        from gradio_client import Client
        return Client(base, verbose=False)

    def _ensure_client(self):
        """Dapatkan Klien yang dihubungi; jika tidak, coba alamat kandidat secara berurutan."""
        if self._client is not None:
            return self._client
        errs = []
        for base in self._candidate_bases():
            try:
                c = self._make_client(base)
                self._client = c
                self._active_base = base
                return c
            except Exception as e:  # noqa: BLE001
                errs.append(f"{base}: {type(e).__name__}")
        raise RuntimeError("Layanan OmniVoice tidak dapat dijangkau: " + " | ".join(errs))

    def _reset_client(self):
        self._client = None
        self._active_base = ""

    # ---- Sintesis ----

    def _predict_sync(self, text: str, preset: dict) -> str:
        """Memblokir panggilan ke grario → mengembalikan jalur lokal wav. Hanya berjalan di kumpulan thread."""
        _t0 = time.monotonic()
        try:
            out = self._predict_inner(text, preset)
            self.fail_streak = 0
            return out
        except Exception:
            self.fail_streak = getattr(self, "fail_streak", 0) + 1
            raise
        finally:
            self.recent_ms.append(int((time.monotonic() - _t0) * 1000))

    def slow_recent(self, limit_ms: int, n: int) -> bool:
        """Apakah n sintesis terakhir melebihi limit_ms (untuk pengawas)."""
        if n <= 0:
            return False
        vals = list(self.recent_ms)[-n:]
        return len(vals) >= n and all(v > limit_ms for v in vals)

    def _predict_inner(self, text: str, preset: dict) -> str:
        params = dict(DEFAULT_PARAMS)
        params.update(preset.get("params") or {})
        with self._lock:
            client = self._ensure_client()
            try:
                if preset.get("kind") == "design":
                    result = client.predict(
                        text, params.get("lang", "Chinese"),
                        int(params.get("ns", 32)), float(params.get("gs", 2.0)),
                        bool(params.get("dn", True)), float(params.get("sp", 1.0)),
                        params.get("du"), bool(params.get("pp", True)),
                        bool(params.get("po", True)),
                        params.get("gender", "Auto"), params.get("age", "Auto"),
                        params.get("pitch", "Auto"), params.get("style", "Auto"),
                        params.get("accent", "Auto"), params.get("dialect", "Auto"),
                        api_name="/_design_fn",
                    )
                else:  # clone
                    from gradio_client import handle_file
                    result = client.predict(
                        text, params.get("lang", "Chinese"),
                        handle_file(preset["ref_audio"]), preset.get("ref_text", ""),
                        "",  # instruct
                        int(params.get("ns", 32)), float(params.get("gs", 2.0)),
                        bool(params.get("dn", True)), float(params.get("sp", 1.0)),
                        params.get("du"), bool(params.get("pp", True)),
                        bool(params.get("po", True)),
                        api_name="/_clone_fn",
                    )
            except Exception as exc:  # noqa: BLE001
                # Klien mungkin gagal karena layanan dimulai ulang: setelah disetel ulang, izinkan pemanggilan ulang di lain waktu
                self._reset_client()
                raise RuntimeError(f"Sintesis OmniVoice gagal: {type(exc).__name__}: {exc}") from exc
        wav_path, status = result[0], result[1]
        if status and "Done" not in str(status) and "sukses" not in str(status):
            # Server terkadang mengembalikan string status yang belum Selesai. Untuk menjadi konservatif, catat tetapi jangan memveto.
            pass
        return str(wav_path)

    async def synth_pcm(self, text: str, preset: dict) -> bytes:
        """Teks → PCM s16le/24kHz/mono. Pengecualian dilempar ke atas, dan mesin memutuskan bagaimana mengakhirinya."""
        if not text.strip():
            return b""
        async with self._loop_lock:
            loop = asyncio.get_running_loop()
            try:
                wav_path = await loop.run_in_executor(None, self._predict_sync, text, preset)
            except RuntimeError:
                raise
            pcm = await loop.run_in_executor(None, audio.decode_to_pcm, wav_path, None, "")
        self._drop_wav(wav_path)
        return pcm

    @staticmethod
    def _drop_wav(wav_path: str) -> None:
        """Produk sintetis segera dibuang setelah digunakan. Latar Belakang (13-10-2026): Klien Gradio mengunduh wav sisi server untuk setiap sintesis
 %TEMP%\\gradio\\<hash>\\audio.wav dan **tidak pernah dibersihkan** —— Uji lari jarak jauh: 5989 file/1,0 GB,
 Ini adalah salah satu objek akumulasi tak terbatas yang dikonfirmasi dalam penyelidikan "Semakin banyak Anda berlari, semakin banyak Anda terjebak". File ini tidak berguna setelah didekode ke PCM."""
        try:
            p = pathlib.Path(wav_path)
            p.unlink(missing_ok=True)
            try:
                p.parent.rmdir()          # Direktori hash yang kosong diambil (jika tidak kosong, OSError akan dibuang dan diabaikan)
            except OSError:
                pass
        except Exception:                 # Kegagalan membersihkan tidak akan mempengaruhi tautan utama sintetis
            pass

    def active_base(self) -> str:
        return self._active_base or self.cfg_base


def sweep_client_cache(max_age_sec: float = 7200) -> int:
    """Bersihkan direktori cache klien gradien (`%TEMP%\\gradio\\<hash>\\`) dan kembalikan jumlah file yang dihapus.

 Mengapa diperlukan (13-10-2026): Gradio_client mengunduh server wav ke direktori ini setiap kali disintesis, **tidak pernah membersihkannya**
 (Tes lari jarak jauh sebenarnya: 5989 file / 1,0GB). Produk Benqiao sendiri telah dihapus satu per satu di _drop_wav, tapi
 **D:\\speech-to-speech Jembatan suara itu (8765) berbagi %TEMP%\\gradio** yang sama dengan jembatan ini, yang diunduh
 Kami tidak memiliki kesempatan untuk menghapus file - jadi kami akan menghapusnya berdasarkan usia (secara default, file yang lebih lama dari 2 jam akan dihapus, dan file dalam perjalanan tidak akan disentuh).
 Overhead: Satu direktori berjalan (dipicu oleh bridge._tts_cache_gc_loop setiap 30 menit), tidak ada proses tambahan."""
    import tempfile
    import time as _time

    n = 0
    now = _time.time()
    root = pathlib.Path(tempfile.gettempdir()) / "gradio"
    try:
        for p in root.rglob("*"):
            try:
                if p.is_file() and now - p.stat().st_mtime > max_age_sec:
                    p.unlink()
                    n += 1
            except OSError:
                pass
    except Exception:                     # noqa: Kegagalan pembersihan BLE001 tidak akan mempengaruhi sintesis
        pass
    return n
