"""Pustaka persona: `personas/<id>.json` Satu set file = beberapa set persona, alihkan pengaturan.

Mengapa menyimpan file secara terpisah (permintaan pengguna 29-10-2026):
 · Satu config.json tidak dapat memuat beberapa set karakter; mengubah karakter tidak boleh menimpa yang lama
 · File json dapat dimasukkan ke git, dicadangkan, langsung dimodifikasi secara manual, dan beberapa karakter dapat dibuat secara paralel

Prioritas efektif (lihat `llm.py::system_prompt`):
 1. `config.json → llm.persona` menunjuk ke file persona (gunakan jika ada)
 2. Jika tidak, kembalilah ke `config.json → llm.system_prompt` (perilaku lama, kompatibel)

Struktur file:
 { "id", "nama", "tagline", "suara", "avatar_note", "system_prompt", "diperbarui" }
"""
from __future__ import annotations

import json
import pathlib
import re
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIR = ROOT / "personas"

_ID_RE = re.compile(r"^[a-z0-9_-]{1,32}$")


def _path(pid: str) -> pathlib.Path:
    return DIR / f"{pid}.json"


def ensure_dir() -> pathlib.Path:
    DIR.mkdir(parents=True, exist_ok=True)
    return DIR


def load_all() -> list[dict]:
    """Baca semua persona (diurutkan berdasarkan nama file). File buruk dilewati dan tidak diledakkan."""
    out: list[dict] = []
    if not DIR.is_dir():
        return out
    for p in sorted(DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:                                # noqa: BLE001
            continue
        if not isinstance(d, dict):
            continue
        d.setdefault("id", p.stem)
        d.setdefault("name", d["id"])
        if not str(d.get("system_prompt") or "").strip():
            continue
        d["file"] = p.name
        out.append(d)
    return out


def get(pid: str) -> dict | None:
    if not pid or not _ID_RE.match(str(pid)):
        return None
    p = _path(str(pid))
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:                                    # noqa: BLE001
        return None
    if not isinstance(d, dict):
        return None
    d.setdefault("id", p.stem)
    d.setdefault("name", d["id"])
    return d


def save(pid: str, data: dict) -> dict:
    """Membuat/menimpa sekumpulan karakter. Id hanya mengizinkan huruf kecil, angka, garis bawah, dan garis."""
    pid = str(pid or "").strip().lower()
    if not _ID_RE.match(pid):
        raise ValueError("ID karakter hanya dapat menggunakan a-z 0-9 _ - (1~32 digit)")
    prompt = str(data.get("system_prompt") or "").strip()
    if not prompt:
        raise ValueError("system_prompt tidak boleh kosong")
    ensure_dir()
    d = {
        "id": pid,
        "name": str(data.get("name") or pid).strip()[:40],
        "tagline": str(data.get("tagline") or "").strip()[:120],
        "voice": str(data.get("voice") or "").strip()[:60],
        "avatar_note": str(data.get("avatar_note") or "").strip()[:200],
        "system_prompt": prompt,
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _path(pid).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    return d


def delete(pid: str) -> bool:
    p = _path(str(pid))
    if p.is_file():
        p.unlink()
        return True
    return False


def _llm_section(conf: dict | None) -> dict:
    """Kompatibel dengan dua jenis parameter masukan: konfigurasi lengkap (dengan bagian llm) atau bagian llm langsung.

 ⚠ Kesalahan 29-10-2026: `LLMClient.conf()` mengembalikan **segmen llm itu sendiri**,
 Di versi awal, hanya `conf["llm"]["persona"]` yang dikenali di sini → tidak akan pernah bisa diperoleh → persona hanya ada di nama saja.
 Dia selalu menggunakan config.llm.system_prompt( Kina ).
    """
    if isinstance(conf, dict):
        inner = conf.get("llm")
        if isinstance(inner, dict):
            return inner
        return conf
    return {}


def active_id(conf: dict) -> str:
    return str(_llm_section(conf).get("persona") or "").strip()


def active_prompt(conf: dict) -> str | None:
    """system_prompt dari karakter saat ini; tidak ada karakter atau file tidak ada → Tidak ada (pemanggil mengembalikan kolom lama)."""
    pid = active_id(conf)
    if not pid:
        return None
    d = get(pid)
    if not d:
        return None
    p = str(d.get("system_prompt") or "").strip()
    return p or None


def brief(d: dict) -> dict:
    """Informasi ringkas untuk antarmuka/halaman (tidak termasuk keseluruhan prompt)."""
    return {
        "id": d.get("id"),
        "name": d.get("name"),
        "tagline": d.get("tagline") or "",
        "voice": d.get("voice") or "",
        "avatar_note": d.get("avatar_note") or "",
        "chars": len(str(d.get("system_prompt") or "")),
        "updated": d.get("updated") or "",
    }
