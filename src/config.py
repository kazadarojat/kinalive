"""config.json membaca dan menulis - konfigurasi teks yang jelas (versi DEV tidak dienkripsi), dengan penulisan atom dan patch penggabungan mendalam.

Perjanjian:
- Apakah load() membaca dari disk setiap saat? Tidak - salinan berada dalam proses, dan operasi penulisan disinkronkan ke disk melalui save_conf().
 Saat memodifikasi file secara eksternal secara manual, Anda dapat menggunakan reload() untuk memaksa membaca ulang (bridge juga menyediakan /api/settings/reload).
- patch() melakukan penggabungan mendalam: {"rtc": {"mode": "customer"}} Hanya mengubah rtc.mode, membiarkan kunci lainnya tidak berubah.
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import sys
import threading

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Variabel lingkungan yang tersedia VIDU_CONF menunjuk ke file konfigurasi lain - digunakan untuk "jangan pindah ke jembatan online dan mulai instance lain untuk pengujian mandiri"
# (Misalnya, ubah sementara bridge.port ke 8796 untuk memverifikasi tautan boot, lihat src/selfcheck_boot.py).
CONF_PATH = pathlib.Path(os.environ.get("VIDU_CONF") or (ROOT / "config.json"))

_lock = threading.Lock()
_conf: dict | None = None


def _is_placeholder(v: str) -> bool:
    """Placeholder dalam konfigurasi sampel (seperti "<isi ID avatar avatar digital Anda di sini>") tidak dimigrasikan sebagai nilai sebenarnya."""
    v = (v or "").strip()
    return (not v) or v.startswith("<") or v.startswith("di sini")


def _migrate(conf: dict) -> dict:
    """Kompatibel dengan konfigurasi lama: config.example.json sebelum 11-2026 menempatkan gambar/aksi di bawah vidu.

 Mesin hanya membaca avatar/aksi tingkat atas. Pengguna lama yang mengisi vidu.avatar_id sesuai contoh lama akan selalu melaporkannya.
 "Gambar tidak dikonfigurasi". Di sini, kunci lama ditampilkan sekali di memori (tanpa menulis kembali ke disk untuk menghindari menyentuh file pengguna);
 Setiap kali pengguna menyimpan pengaturan di masa mendatang, struktur baru akan selesai secara alami.
    """
    vidu = conf.get("vidu")
    if not isinstance(vidu, dict):
        return conf
    old_avatar_id = str(vidu.pop("avatar_id", "") or "").strip()
    avatar = conf.get("avatar")
    if not _is_placeholder(old_avatar_id):
        if not isinstance(avatar, dict):
            avatar = conf["avatar"] = {}
        # Mempertahankan pilihan pengguna ketika bidang tingkat atas sudah ada, termasuk pembersihan aktif.
        if "avatar_id" not in avatar and "image_uri" not in avatar:
            avatar["avatar_id"] = old_avatar_id
            print("[config] Kompatibel dengan konfigurasi lama: vidu.avatar_id → avatar.avatar_id", file=sys.stderr)

    old_action = vidu.pop("action", None)
    if isinstance(old_action, dict):
        library_id = str(old_action.get("library_id") or "").strip()
        if not _is_placeholder(library_id) and library_id != "0":
            action = conf.get("action")
            if not isinstance(action, dict):
                action = conf["action"] = {}
            current_id = str(action.get("library_id") or "").strip()
            # Contoh lama hadir dengan nilai default tingkat atas 0 dan pustaka tindakan kustom di bawah vidu.
            if action.get("enabled") is not False and (_is_placeholder(current_id) or current_id == "0"):
                action.setdefault("enabled", True)
                action["library_id"] = library_id
                print("[config] Kompatibel dengan konfigurasi lama: vidu.action.library_id → action.library_id", file=sys.stderr)
    return conf


def load() -> dict:
    global _conf
    with _lock:
        if _conf is None:
            _conf = _migrate(json.loads(CONF_PATH.read_text(encoding="utf-8")))
        return _conf


def reload() -> dict:
    global _conf
    with _lock:
        _conf = _migrate(json.loads(CONF_PATH.read_text(encoding="utf-8")))
        return _conf


def save_conf(conf: dict) -> None:
    """Tulisan atom + tinggalkan .bak dari versi sebelumnya."""
    global _conf
    with _lock:
        bak = CONF_PATH.with_suffix(".json.bak")
        try:
            if CONF_PATH.exists():
                bak.write_text(CONF_PATH.read_text(encoding="utf-8"), encoding="utf-8")
        except Exception:
            pass
        tmp = CONF_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(conf, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(CONF_PATH)
        _conf = conf


def deep_merge(base: dict, updates: dict) -> dict:
    """Gabungkan pembaruan secara mendalam ke dalam salinan basis dan kembalikan dict baru (semantik penggantian dict/daftar: dict rekursif, sisanya diganti)."""
    out = copy.deepcopy(base)
    for k, v in (updates or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def patch(updates: dict) -> dict:
    """Penggabungan mendalam diperbarui dan ditempatkan, dan konfigurasi gabungan lengkap dikembalikan."""
    merged = deep_merge(load(), updates or {})
    save_conf(merged)
    return merged


def public() -> dict:
    """Tampilan yang tidak peka (untuk front-end): api_key / app_key / secret_key hanya mengembalikan apakah sudah diisi + mask."""
    conf = copy.deepcopy(load())

    def mask(v: str) -> str:
        if not v:
            return ""
        return (v[:6] + "…" + v[-4:]) if len(v) > 12 else "…"

    vidu = conf.get("vidu") or {}
    if vidu.get("api_key"):
        vidu["api_key_masked"] = mask(vidu["api_key"])
        vidu["api_key_set"] = True
        del vidu["api_key"]
    else:
        vidu["api_key_set"] = False
    if vidu.get("api_keys") is not None:          # Daftar kunci cadangan tidak akan pernah mengembalikan teks yang jelas
        vidu["api_keys_count"] = len(vidu["api_keys"])
        del vidu["api_keys"]
    artc = ((conf.get("rtc") or {}).get("artc") or {})
    if artc.get("app_key"):
        artc["app_key_masked"] = mask(artc["app_key"])
        artc["app_key_set"] = True
        del artc["app_key"]
    else:
        artc["app_key_set"] = False
    trtc = ((conf.get("rtc") or {}).get("trtc") or {})
    if trtc.get("secret_key"):
        trtc["secret_key_masked"] = mask(trtc["secret_key"])
        trtc["secret_key_set"] = True
        del trtc["secret_key"]
    else:
        trtc["secret_key_set"] = False
    return conf
