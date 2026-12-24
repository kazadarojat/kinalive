"""Sub-paket TTS: omnivoice (koneksi langsung ke mesin lokal) / say (suara sistem macOS) / audio (alat PCM terpadu).

Paket ini **tidak melewati** jembatan ucapan D:\\speech-to-speech - versi komponen avatar digital memiliki status TTS sendiri
(Preset nada bersifat independen dan bersemangat), dan tidak saling mempengaruhi dengan konsumen seperti pembacaan komentar live; lapisan bawah berbagi mesin OmniVoice WSL2.

pilihan penyedia (config.json → tts.provider):
 ""/"omnivoice" → OmniVoice (WSL2/CUDA, perilaku default asli, pengguna Windows tidak terpengaruh)
 "say"/"macos" → macOS hadir dengan say (tidak memerlukan GPU, offline; cocok untuk Apple Silicon)
"""
from __future__ import annotations

SAY_ALIASES = {"say", "macos", "macos-say", "mac", "darwin"}
EDGE_ALIASES = {"edge", "edge-tts", "edgetts"}
SF_ALIASES = {"siliconflow", "cosyvoice", "sf", "silicon-flow"}
MLX_ALIASES = {"mlx", "mlx-audio", "mlxaudio", "omnivoice-mlx"}


def provider_name(cfg: dict) -> str:
    p = str((cfg or {}).get("provider") or "").strip().lower()
    if p in SAY_ALIASES:
        return "say"
    if p in EDGE_ALIASES:
        return "edge"
    if p in SF_ALIASES:
        return "siliconflow"
    if p in MLX_ALIASES:
        return "mlx"
    return "omnivoice"


def build(cfg: dict):
    """Tekan config tts.provider untuk membuat instance TTS (dibagikan oleh mesin / koubo)."""
    cfg = cfg or {}
    name = provider_name(cfg)
    if name == "say":
        from .say import MacSayTTS
        tts = MacSayTTS(cfg)
    elif name == "edge":
        from .edge import EdgeTTS
        tts = EdgeTTS(cfg)
    elif name == "siliconflow":
        from .siliconflow import SiliconFlowTTS
        tts = SiliconFlowTTS(cfg)
    elif name == "mlx":
        from .mlx import MlxTTS
        tts = MlxTTS(cfg)
    else:
        from .omnivoice import OmniVoiceTTS
        tts = OmniVoiceTTS(cfg.get("omnivoice_base") or "",
                           cfg.get("omnivoice_timeout_sec") or 120)
    tts.provider = name      # Gunakan ini untuk menentukan apakah akan membangun kembali instance ketika ingin menyediakannya kepada penyedia
    return tts


def voices(cfg: dict) -> dict:
    """Daftar preset nada penyedia saat ini."""
    cfg = cfg or {}
    name = provider_name(cfg)
    if name == "say":
        from .say import scan_voices
        found = scan_voices(cfg.get("voices_dir") or "")
        if found:
            return found
        voice = str(cfg.get("say_voice") or "Tingting")
        return {voice: {"name": voice, "label": voice, "kind": "say", "voice": voice}}
    if name == "edge":
        from .edge import BUILTIN_VOICES, scan_voices
        found = scan_voices(cfg.get("voices_dir") or "")
        if found:
            return found
        default = str(cfg.get("edge_voice") or "zh-CN-XiaoxiaoNeural")
        out = {k: dict(v) for k, v in BUILTIN_VOICES.items()}
        if default not in {v["voice"] for v in out.values()}:
            out["default"] = {"name": "default", "label": default, "kind": "edge",
                              "voice": default, "rate": "+0%", "pitch": "+0Hz"}
        return out
    if name == "siliconflow":
        from .siliconflow import BUILTIN_VOICES, scan_voices
        found = scan_voices(cfg.get("voices_dir") or "")
        if found:
            return found
        out = {k: dict(v) for k, v in BUILTIN_VOICES.items()}
        default = str(cfg.get("sf_voice") or "")
        if default and default not in {v["voice"] for v in out.values()}:
            out["default"] = {"name": "default", "label": default, "kind": "siliconflow",
                              "voice": default, "speed": 1.0}
        return out
    if name == "mlx":
        from .mlx import BUILTIN_VOICES, scan_voices
        out = {k: dict(v) for k, v in BUILTIN_VOICES.items()}   # Patch default (tidak ada audio referensi) selalu dapat dipilih
        out.update(scan_voices(cfg.get("voices_dir") or ""))
        return out
    from .omnivoice import scan_voices
    return scan_voices(cfg.get("voices_dir") or "")
