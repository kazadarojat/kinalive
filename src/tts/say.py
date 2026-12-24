"""Adaptasi TTS (`/usr/bin/say`) asli macOS - memungkinkan seluruh tautan "berbicara" di Mac tanpa kartu grafis NVIDIA.

Penentuan posisi: OmniVoice memerlukan CUDA (flashinfer), yang tidak dapat berjalan di Apple Silicon. Adaptor ini disertakan dengan sistem
`say` menyintesis ucapan (sepenuhnya offline, tidak perlu mengunduh model, tunda ~1 detik), mengeluarkan AIFF dan kemudian menyerahkannya ke ffmpeg untuk konversi terpadu
PCM s16le/24kHz/mono (persis sama dengan ekspor OmniVoice, tidak diperlukan perubahan upstream).

Konvensi suara (gunakan kembali tts.voices_dir, direktori yang sama dengan preset OmniVoice tidak mempengaruhi satu sama lain):
 Subfoldernya berisi say.json → {"voice": "Tingting", "rate": 200, "label": "Tingting"}
 Nama-nama di voice = `say -v '?'` (pertama gunakan `say -v '?' | grep zh_CN` untuk melihat mana yang ada di sana)
 rate = kecepatan bicara (kata/menit, jika dihilangkan, gunakan default sistem; bahasa Mandarin umumnya 180~220)
Direktori lain (design.json / ref_audio.*) secara otomatis dilewati - itu untuk OmniVoice.

Jika tidak ada say.json, gunakan config `tts.say_voice` (tingting default) sebagai satu-satunya suara.
"""
from __future__ import annotations

import asyncio
import collections
import json
import os
import pathlib
import subprocess
import tempfile
import time

from . import audio

SAY = "/usr/bin/say"
TAIL = (0.5, 30)                       # Batas waktu komposisi = len(teks)*0,5 + 30 detik


def scan_voices(voices_dir: str) -> dict[str, dict]:
    """Pindai direktori suara → {name: preset}; hanya direktori yang berisi say.json."""
    out: dict[str, dict] = {}
    base = pathlib.Path(voices_dir or "")
    if not base.is_dir():
        return out
    for entry in sorted(base.iterdir()):
        f = entry / "say.json"
        if not (entry.is_dir() and f.is_file()):
            continue
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            continue
        out[entry.name] = {
            "name": entry.name,
            "label": str(p.get("label") or entry.name),
            "kind": "say",
            "voice": str(p.get("voice") or "Tingting"),
            "rate": p.get("rate"),
        }
    return out


class MacSayTTS:
    """Konsisten dengan tipe bebek OmniVoiceTTS (mesin/jembatan hanya mengenali anggota ini)."""

    def __init__(self, cfg: dict):
        cfg = cfg or {}
        self.cfg_base = ""                                 # Tidak ada layanan jarak jauh; biarkan kosong
        self.timeout_sec = 120.0
        self.default_voice = str(cfg.get("say_voice") or "Tingting")
        self.recent_ms = collections.deque(maxlen=12)
        self.restart_count = 0
        self.last_restart_at = 0.0
        self.fail_streak = 0                   # Nama yang sama dengan OmniVoiceTTS: Watchdog membacanya
        self._lock = asyncio.Lock()            # katakanlah serialisasi tingkat proses, tidak masalah jika tidak cepat

    # ---- Antarmuka baca-saja yang selaras dengan OmniVoiceTTS ----

    def slow_recent(self, limit_ms: int, n: int) -> bool:
        if n <= 0:
            return False
        vals = list(self.recent_ms)[-n:]
        return len(vals) >= n and all(v > limit_ms for v in vals)

    def active_base(self) -> str:
        return "katakan (asli)"

    # ---- Sintesis ----

    def _preset_voice_rate(self, preset: dict) -> tuple[str, str | None]:
        preset = preset or {}
        voice = str(preset.get("voice") or self.default_voice)
        rate = preset.get("rate")
        return voice, (str(int(rate)) if rate not in (None, "") else None)

    def _synth_sync(self, text: str, preset: dict) -> str:
        """Pemblokiran: ucapkan → jalur AIFF sementara. Hanya berjalan di kumpulan thread."""
        voice, rate = self._preset_voice_rate(preset)
        fd, path = tempfile.mkstemp(suffix=".aiff")
        os.close(fd)
        args = [SAY, "-v", voice, "-o", path, "-f", "-"]
        if rate:
            args += ["-r", rate]
        timeout = max(20.0, len(text) * TAIL[0] + TAIL[1])
        try:
            r = subprocess.run(args, input=text.encode("utf-8"),
                               capture_output=True, timeout=timeout)
            if r.returncode != 0:
                raise RuntimeError(
                    f"katakanlah sintesis gagal (rc={r.returncode}): "
                    f"{r.stderr.decode('utf-8', 'ignore')[:200]}")
            if os.path.getsize(path) == 0:
                raise RuntimeError(f"katakanlah tidak menghasilkan audio (nada {voice!r} Sudah terpasang?)")
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        return path

    async def synth_pcm(self, text: str, preset: dict) -> bytes:
        """Teks → PCM s16le/24kHz/mono. Pengecualian dilempar ke atas, dan mesin memutuskan bagaimana mengakhirinya."""
        if not text.strip():
            return b""
        async with self._lock:
            loop = asyncio.get_running_loop()
            t0 = time.monotonic()
            try:
                aiff = await loop.run_in_executor(None, self._synth_sync, text, preset)
                self.fail_streak = 0
            except Exception:
                self.fail_streak += 1
                raise
            finally:
                self.recent_ms.append(int((time.monotonic() - t0) * 1000))
            try:
                return await loop.run_in_executor(None, audio.decode_to_pcm, aiff, None, "")
            finally:
                try:
                    os.unlink(aiff)
                except OSError:
                    pass
