"""Adaptasi MLX OmniVoice - Menjalankan mesin k2-fsa/OmniVoice resmi secara asli di Apple Silicon.

Mengapa ini layak dilakukan: Proyek asli menjalankan k2-fsa/OmniVoice (memerlukan CUDA) di Windows; mlx-audio
Mem-portingnya ke MLX (pengukuran aktual M4 Pro: tidak ada nada referensi 0,7 detik yang disintesis audio 7 detik, kecepatan waktu nyata 0,10;
Kloning sampel nol 1,5~2,6s/8s). TTS generatif, ritmenya jauh lebih baik daripada edge-tts, dan dapat mengkloning referensi apa pun
Audio (seperti aksen Taiwan) - terputus dari Internet, tanpa biaya API, suara yang dapat disesuaikan sepenuhnya.

Dependensi (opsional, jangan masukkan persyaratan.txt, agar tidak menyeret pengguna platform lain ke bawah):
 instalasi uv pip --python .venv/bin/python mlx-audio
Bobot model diunduh secara otomatis dari HF (default mlx-community/OmniVoice-bfloat16, ~1,5GB,
di-cache di ~/.cache/huggingface).

Konfigurasi (config.json → tts):
 "penyedia": "mlx",
 "mlx_lang": "zh",
 "mlx_num_steps": 8, # Jumlah langkah difusi, semakin besar, semakin stabil dan lambat
 "mlx_ref_audio": "assets/local/ref-tw.wav", # Biarkan kosong = suara default
 "mlx_ref_text": "Referensikan apa yang dikatakan dalam audio"

Prasetel suara (gunakan kembali tts.voices_dir, subfolder berisi mlx.json):
 {"ref_audio": "ref.wav", "ref_text": "Teks audio referensi", "label": "aksen Taiwan"}
"""
from __future__ import annotations

import asyncio
import collections
import json
import pathlib
import tempfile
import time

import numpy as np

from . import audio

DEFAULT_MODEL = "mlx-community/OmniVoice-bfloat16"

BUILTIN_VOICES: dict[str, dict] = {
    "mlx_default": {"name": "mlx_default", "label": "MLX·Nada default OmniVoice",
                    "kind": "mlx", "ref_audio": "", "ref_text": ""},
}


def scan_voices(voices_dir: str) -> dict[str, dict]:
    """Pindai direktori timbre → {name: preset}; subfolder yang berisi mlx.json (dengan audio referensi) dihitung sebagai warna nada yang dikloning."""
    out: dict[str, dict] = {}
    base = pathlib.Path(voices_dir or "")
    if not base.is_dir():
        return out
    for entry in sorted(base.iterdir()):
        f = entry / "mlx.json"
        if not (entry.is_dir() and f.is_file()):
            continue
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            continue
        ref = str(p.get("ref_audio") or "")
        if ref and not pathlib.Path(ref).is_absolute():
            ref = str((base / entry.name / ref).resolve())
        out[entry.name] = {
            "name": entry.name,
            "label": str(p.get("label") or entry.name),
            "kind": "mlx",
            "ref_audio": ref,
            "ref_text": str(p.get("ref_text") or ""),
        }
    return out


def _est_duration_s(text: str) -> float:
    """Perkiraan durasi menurut bahasa Mandarin ~0,22 detik/kata. Model ini menghasilkan audio pada waktu yang tetap, dan bagian belakangnya tidak bersuara jika dilebih-lebihkan.
 Pangkas ujung _trim; jika terlalu sedikit akan terpotong, jadi lebih baik lebih banyak daripada lebih sedikit."""
    n = sum(1 for ch in text if ord(ch) > 0x2E80)          # CJK
    n += sum(1 for ch in text if ch.isascii() and ch.isalnum())
    return min(20.0, max(2.0, 1.2 + 0.22 * n))


def _trim_tail(pcm: bytes, threshold: int = 300, keep_ms: int = 120) -> bytes:
    """Potong keheningan ekor (model dihasilkan dengan durasi tetap, dan perkiraan panjangnya adalah keheningan, memperlambat bentuk mulut)."""
    if not pcm:
        return pcm
    a = np.frombuffer(pcm, dtype=np.int16)
    idx = np.nonzero(np.abs(a) > threshold)[0]
    if idx.size == 0:
        return pcm
    keep = min(len(a), int(idx[-1]) + 24000 * keep_ms // 1000)
    return a[:keep].tobytes()


class MlxTTS:
    """Konsisten dengan pengetikan bebek OmniVoiceTTS/EdgeTTS. Model dimuat saat pertama kali disintesis (sekitar 2 detik)."""

    def __init__(self, cfg: dict):
        cfg = cfg or {}
        self.cfg_base = ""
        self.model_id = str(cfg.get("mlx_model") or DEFAULT_MODEL)
        self.lang = str(cfg.get("mlx_lang") or "zh")
        self.num_steps = int(cfg.get("mlx_num_steps") or 32)   # Standar resminya adalah 32; <16 suara akan merusak artefak
        self.instruct = str(cfg.get("mlx_instruct") or "")     # Arahan gaya (memengaruhi nada/kecepatan jika didukung oleh model)
        self.default_ref = str(cfg.get("mlx_ref_audio") or "")
        self.default_ref_text = str(cfg.get("mlx_ref_text") or "")
        self.timeout_sec = 120.0
        self.recent_ms = collections.deque(maxlen=12)
        self.restart_count = 0
        self.last_restart_at = 0.0
        self.fail_streak = 0
        self._lock = asyncio.Lock()
        self._loaded = False
        self._load_err = ""

    def slow_recent(self, limit_ms: int, n: int) -> bool:
        if n <= 0:
            return False
        vals = list(self.recent_ms)[-n:]
        return len(vals) >= n and all(v > limit_ms for v in vals)

    def active_base(self) -> str:
        if self._load_err:
            return f"mlx(Pemuatan gagal: {self._load_err[:40]})"
        return f"mlx({self.model_id})" if self._loaded else "mlx (tidak dimuat)"

    # ---------- Pemuatan model (dilakukan di thread, tidak ada loop peristiwa yang macet) ----------

    def _load_sync(self) -> None:
        import mlx.core as mx
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        from mlx_audio.codec.models.higgs_audio.higgs_audio import HiggsAudioTokenizer
        from mlx_audio.tts.models.omnivoice.omnivoice import Model, OmniVoiceConfig

        mp = snapshot_download(self.model_id)
        config = OmniVoiceConfig.from_dict(json.load(open(f"{mp}/config.json")))
        model = Model(config)
        weights = model.sanitize(dict(mx.load(f"{mp}/model.safetensors")))
        model.load_weights(list(weights.items()))
        mx.eval(model.parameters())
        self._model = model
        self._tok = HiggsAudioTokenizer.from_pretrained(mp)
        self._text_tok = AutoTokenizer.from_pretrained(mp)
        self._loaded = True

    async def preload(self) -> bool:
        """Ini dapat dipanggil ketika jembatan dimulai, dan model ~2GB dipindahkan ke memori terlebih dahulu. Jika gagal, jangan dibuang dan catat alasannya."""
        async with self._lock:
            if self._loaded:
                return True
            try:
                await asyncio.to_thread(self._load_sync)
                return True
            except Exception as e:                         # noqa: BLE001
                self._load_err = f"{type(e).__name__}: {str(e)[:120]}"
                return False

    # ---------- Sintesis ----------

    def _generate_sync(self, text: str, ref_audio: str, ref_text: str,
                       instruct: str = "") -> bytes:
        """Pembuatan versi yang diblokir → Jalur file wav sementara. Jalankan di to_thread."""
        import mlx.core as mx                              # noqa: F401
        from mlx_audio.audio_io import write as audio_write

        dur = _est_duration_s(text)
        kwargs = {"duration_s": dur, "num_steps": self.num_steps}
        if instruct and instruct != "None":
            kwargs["instruct"] = instruct
        if ref_audio and pathlib.Path(ref_audio).is_file():
            kwargs["ref_audio"] = ref_audio
            kwargs["ref_text"] = ref_text or ""
        last_err: Exception | None = None
        for attempt in range(2):                           # MLX kadang-kadang gelisah, coba lagi
            try:
                audio = []
                sr = 24000
                for r in self._model.generate(text=text, language=self.lang,
                                              tokenizer=self._tok,
                                              text_tokenizer=self._text_tok, **kwargs):
                    audio.append(np.array(r.audio))
                    sr = r.sample_rate
                if not audio:
                    raise RuntimeError("MLX OmniVoice mengembalikan audio kosong")
                pcm = np.concatenate(audio).astype(np.float32)
                pcm = np.clip(pcm, -1.0, 1.0)
                fd = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                audio_write(fd.name, pcm, sr)
                fd.close()
                return fd.name
            except Exception as e:                         # noqa: BLE001
                last_err = e
        raise RuntimeError(f"Sintesis MLX gagal: {type(last_err).__name__}: {str(last_err)[:150]}")

    async def synth_pcm(self, text: str, preset: dict) -> bytes:
        """Teks → PCM s16le/24kHz/mono."""
        if not text.strip():
            return b""
        if not self._loaded:
            ok = await self.preload()
            if not ok:
                raise RuntimeError(
                    f"Pemuatan model MLX OmniVoice gagal ({self._load_err})."
                    "Untuk penggunaan pertama kali, silakan jalankan: uv pip install --python .venv/bin/python mlx-audio")
        preset = preset or {}
        ref_audio = str(preset.get("ref_audio") or self.default_ref or "")
        ref_text = str(preset.get("ref_text") or self.default_ref_text or "")

        loop = asyncio.get_running_loop()
        t0 = time.monotonic()
        async with self._lock:
            try:
                tmp = await loop.run_in_executor(
                    None, self._generate_sync, text, ref_audio, ref_text,
                    str(preset.get("instruct") or self.instruct or ""))
                try:
                    pcm = await loop.run_in_executor(
                        None, audio.decode_to_pcm, tmp, None, "")
                finally:
                    try:
                        pathlib.Path(tmp).unlink(missing_ok=True)
                    except OSError:
                        pass
                self.fail_streak = 0
            except Exception:
                self.fail_streak += 1
                raise
            finally:
                self.recent_ms.append(int((time.monotonic() - t0) * 1000))
        return _trim_tail(pcm)
