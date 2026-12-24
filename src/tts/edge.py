"""adaptasi edge-tts (nada saraf online Microsoft) - suara wanita China gratis berkualitas tinggi, tidak memerlukan Kunci.

Penentuan posisi: macOS menyatakan mesin suara, OmniVoice dan harus memiliki kartu grafis NVIDIA; edge-tts menggunakan Microsoft
Antarmuka "membaca" online Edge, timbrenya mirip dengan orang sungguhan (Xiaoxiao / Xiaoyi, dll.), penundaannya ~0,5~1,5 detik, Python murni.
Harga: **Tergantung pada jaringan dan merupakan antarmuka tidak resmi**, mungkin terbatas atau tidak valid - rekomendasi lingkungan produksi siaran langsung
Prioritas diberikan pada OmniVoice jarak jauh (suara yang dapat dikloning), edge-tts sebagai solusi awal tanpa biaya.

Ketergantungan: uv pip install edge-tts (synth_pcm akan menimbulkan kesalahan dengan perintah instalasi ketika hilang untuk pertama kalinya)

Prasetel suara (gunakan kembali tts.voices_dir, subfolder berisi edge.json):
 {"voice": "zh-CN-XiaoxiaoNeural", "rate": "+10%", "pitch": "+2Hz", "label": "Xiaoxiao"}
Jika tidak ada edge.json, gunakan config `tts.edge_voice` (Xiaomi default) sebagai satu-satunya suara.
"""
from __future__ import annotations

import asyncio
import collections
import json
import pathlib
import tempfile
import time

from . import audio

# Preset bawaan ketika tidak ada voices_dir: Saya memilih beberapa yang cocok untuk persona "Gadis Manis host"
BUILTIN_VOICES: dict[str, dict] = {
    "xiaoxiao": {"name": "xiaoxiao", "label": "Xiaoxiao ·Manis dan lembut",
                 "kind": "edge", "voice": "zh-CN-XiaoxiaoNeural",
                 "rate": "+0%", "pitch": "+0Hz"},
    "xiaoxiao_fast": {"name": "xiaoxiao_fast", "label": "Xiaoxiao ·berbicara sedikit lebih cepat",
                      "kind": "edge", "voice": "zh-CN-XiaoxiaoNeural",
                      "rate": "+12%", "pitch": "+0Hz"},
    "xiaoxiao_tuan": {"name": "xiaoxiao_tuan", "label": "Xiaoxiao ·Sister Si (nada +25, 4% lebih lambat)",
                      "kind": "edge", "voice": "zh-CN-XiaoxiaoNeural",
                      "rate": "-4%", "pitch": "+25Hz"},
    "xiaoyi": {"name": "xiaoyi", "label": "Xiaoyi · lincah dan ceria",
               "kind": "edge", "voice": "zh-CN-XiaoyiNeural",
               "rate": "+0%", "pitch": "+2Hz"},
    "xiaoyi_tuan": {"name": "xiaoyi_tuan", "label": "Xiaoyi ·Sister Si (nada +20, 4% lebih lambat)",
                    "kind": "edge", "voice": "zh-CN-XiaoyiNeural",
                    "rate": "-4%", "pitch": "+20Hz"},
    "yujie": {"name": "yujie", "label": "Yujie·Lengyan (nada Xiaomi -12, 2% lebih lambat)",
              "kind": "edge", "voice": "zh-CN-XiaoxiaoNeural",
              "rate": "-2%", "pitch": "-12Hz"},
    "yujie_deep": {"name": "yujie_deep", "label": "Yujie·Rendah dan malas (Xiaoxiao pitch -18, 5% lebih lambat)",
                   "kind": "edge", "voice": "zh-CN-XiaoxiaoNeural",
                   "rate": "-5%", "pitch": "-18Hz"},
    "yujie_yi": {"name": "yujie_yi", "label": "Yu Jie·Sa Shuang (Xiaoyi Pitch-8)",
                 "kind": "edge", "voice": "zh-CN-XiaoyiNeural",
                 "rate": "+0%", "pitch": "-8Hz"},
    "yujie_light": {"name": "yujie_light", "label": "Yujie·Penyetelan cahaya (Xiaoxiao pitch-8, paling alami)",
                    "kind": "edge", "voice": "zh-CN-XiaoxiaoNeural",
                    "rate": "+0%", "pitch": "-8Hz"},
    # Adik keren yang malas: turunkan + jelas pelan-pelan (kelambatan adalah kunci dari "malas", menurunkan nada saja sudah berarti "saudara perempuan kerajaan")
    "cool_jie": {"name": "cool_jie", "label": "Adik Keren yang Malas (Xiaoxiao pitch-14, 12% lebih lambat)",
                 "kind": "edge", "voice": "zh-CN-XiaoxiaoNeural",
                 "rate": "-12%", "pitch": "-14Hz"},
    "cool_jie_lazy": {"name": "cool_jie_lazy", "label": "Kakak pemalas yang keren·sangat malas (Xiaoxiao pitch-16 lambat 18%)",
                      "kind": "edge", "voice": "zh-CN-XiaoxiaoNeural",
                      "rate": "-18%", "pitch": "-16Hz"},
    "cool_jie_yi": {"name": "cool_jie_yi", "label": "Adik Keren·Magnet Rendah (Xiaoyi Pitch-10 Lebih Lambat 10%)",
                    "kind": "edge", "voice": "zh-CN-XiaoyiNeural",
                    "rate": "-10%", "pitch": "-10Hz"},
    # Aksen Selatan: Aksen Taiwan paling dekat dengan "Mandarin Selatan"; Aksen Kanton membaca pengucapan Kanton
    "tw_chen": {"name": "tw_chen", "label": "Aksen Selatan · Aksen Taiwan Xiaochen",
                "kind": "edge", "voice": "zh-TW-HsiaoChenNeural",
                "rate": "+0%", "pitch": "+0Hz"},
    "tw_yu": {"name": "tw_yu", "label": "Aksen Selatan· Aksen Taiwan Xiaoyu (Ruannuo)",
              "kind": "edge", "voice": "zh-TW-HsiaoYuNeural",
              "rate": "+0%", "pitch": "+0Hz"},
    "hk_maan": {"name": "hk_maan", "label": "Kanton·Hong Kong Xiaoman (baca bahasa Kanton)",
                "kind": "edge", "voice": "zh-HK-HiuMaanNeural",
                "rate": "+0%", "pitch": "+0Hz"},
    # Aksen Selatan × Yu Jie Xiang
    "tw_chen_yujie": {"name": "tw_chen_yujie", "label": "Yujie·aksen Taiwan Xiaochen (pitch-8)",
                      "kind": "edge", "voice": "zh-TW-HsiaoChenNeural",
                      "rate": "+0%", "pitch": "-8Hz"},
    "tw_yu_yujie": {"name": "tw_yu_yujie", "label": "Yujie·Aksen Taiwan Xiaoyu (lembut dan seperti lilin, nada-8)",
                    "kind": "edge", "voice": "zh-TW-HsiaoYuNeural",
                    "rate": "+0%", "pitch": "-8Hz"},
}

AUDIO_OK = ("audio", )


def _num(s: str, suffix: str) -> float:
    """'+12%' / '-18Hz' → titik mengambang; tidak dapat diartikan sebagai 0."""
    try:
        return float(str(s).strip().removeprefix("+").removesuffix(suffix))
    except Exception:                                      # noqa: BLE001
        return 0.0


def _jitter(params: dict) -> dict:
    """Tambahkan mikro-jitter acak dengan kecepatan bicara ±1,5% / nada ±1,2Hz ke setiap kalimat.

 Nada dan ritme setiap kalimat ucapan orang sungguhan akan sedikit berubah, dan parameter tetap akan membuat siaran langsung terdengar "terlalu stabil"—
 Ini adalah salah satu sumber khas dari pengertian AI. Amplitudo gentar sengaja dijaga dekat dengan ambang pendengaran: ada perubahan, dan tidak dapat didengar sebagai "disesuaikan".
    """
    import random
    out = dict(params)
    r = int(round(_num(out["rate"], "%") + random.uniform(-1.5, 1.5)))
    p = int(round(_num(out["pitch"], "Hz") + random.uniform(-1.2, 1.2)))
    out["rate"] = f"{r:+d}%"
    out["pitch"] = f"{p:+d}Hz"
    return out


def scan_voices(voices_dir: str) -> dict[str, dict]:
    """Pindai direktori suara → {name: preset}; hanya direktori yang berisi edge.json."""
    out: dict[str, dict] = {}
    base = pathlib.Path(voices_dir or "")
    if not base.is_dir():
        return out
    for entry in sorted(base.iterdir()):
        f = entry / "edge.json"
        if not (entry.is_dir() and f.is_file()):
            continue
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            continue
        out[entry.name] = {
            "name": entry.name,
            "label": str(p.get("label") or entry.name),
            "kind": "edge",
            "voice": str(p.get("voice") or "zh-CN-XiaoxiaoNeural"),
            "rate": str(p.get("rate") or "+0%"),
            "pitch": str(p.get("pitch") or "+0Hz"),
            "volume": str(p.get("volume") or "+0%"),
        }
    return out


class EdgeTTS:
    """Konsisten dengan tipe bebek OmniVoiceTTS / MacSayTTS (mesin / jembatan hanya mengenali anggota ini)."""

    def __init__(self, cfg: dict):
        cfg = cfg or {}
        self.cfg_base = ""                                  # Tidak ada layanan jarak jauh; biarkan kosong
        self.timeout_sec = 60.0
        self.default_voice = str(cfg.get("edge_voice") or "zh-CN-XiaoxiaoNeural")
        self.default_rate = str(cfg.get("edge_rate") or "+0%")
        self.default_pitch = str(cfg.get("edge_pitch") or "+0Hz")
        self.default_volume = str(cfg.get("edge_volume") or "+0%")
        self.jitter = bool(cfg.get("edge_jitter", True))    # Mikro-jitter kalimat demi kalimat: Melawan perasaan AI yang "terlalu stabil".
        self.recent_ms = collections.deque(maxlen=12)
        self.restart_count = 0
        self.last_restart_at = 0.0
        self.fail_streak = 0                                # Nama yang sama dengan OmniVoiceTTS: Watchdog membacanya
        self._lock = asyncio.Lock()

    # ---- Antarmuka baca-saja yang selaras dengan OmniVoiceTTS ----

    def slow_recent(self, limit_ms: int, n: int) -> bool:
        if n <= 0:
            return False
        vals = list(self.recent_ms)[-n:]
        return len(vals) >= n and all(v > limit_ms for v in vals)

    def active_base(self) -> str:
        return "edge-tts (Microsoft online)"

    # ---- Sintesis ----

    def _params(self, preset: dict) -> dict:
        preset = preset or {}
        params = {
            "voice": str(preset.get("voice") or self.default_voice),
            "rate": str(preset.get("rate") or self.default_rate),
            "pitch": str(preset.get("pitch") or self.default_pitch),
            "volume": str(preset.get("volume") or self.default_volume),
        }
        if self.jitter:
            params = _jitter(params)
        return params

    async def synth_pcm(self, text: str, preset: dict) -> bytes:
        """Teks → PCM s16le/24kHz/mono. Pengecualian dilempar ke atas, dan mesin memutuskan bagaimana mengakhirinya."""
        if not text.strip():
            return b""
        try:
            import edge_tts
        except ImportError as e:                           # noqa: F811
            raise RuntimeError(
                "edge-tts tidak diinstal: jalankan uv pip install --python .venv/bin/python edge-tts di direktori root proyek"
            ) from e

        params = self._params(preset)
        async with self._lock:
            loop = asyncio.get_running_loop()
            t0 = time.monotonic()
            try:
                buf = bytearray()

                async def _pull() -> None:
                    com = edge_tts.Communicate(text, voice=params["voice"],
                                               rate=params["rate"],
                                               pitch=params["pitch"],
                                               volume=params["volume"])
                    async for chunk in com.stream():
                        if chunk["type"] in AUDIO_OK:
                            buf.extend(chunk["data"])

                await asyncio.wait_for(_pull(), timeout=self.timeout_sec)
                if not buf:
                    raise RuntimeError("edge-tts mengembalikan audio kosong (antarmuka mungkin terbatas, coba lagi nanti)")
                self.fail_streak = 0
            except Exception:
                self.fail_streak += 1
                raise
            finally:
                self.recent_ms.append(int((time.monotonic() - t0) * 1000))

            # mp3 drop file sementara → konversi terpadu ffmpeg ke PCM (persis sama dengan ekspor OmniVoice)
            fd = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
            try:
                fd.write(bytes(buf))
                fd.close()
                return await loop.run_in_executor(
                    None, audio.decode_to_pcm, fd.name, None, "")
            finally:
                try:
                    pathlib.Path(fd.name).unlink(missing_ok=True)
                except OSError:
                    pass
