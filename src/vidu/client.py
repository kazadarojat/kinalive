"""Klien HTTP versi komponen Vidu (s_avatar/component) - sepenuhnya asinkron (httpx.AsyncClient).

Titik akhir (dari dokumen resmi "Parameter Terperinci" + tabel titik akhir yang diukur dengan versi proyek waktu nyata):
- POST /live/s_avatar/component membuat sesi versi komponen (entri inti)
- DAPATKAN /live/v1/lives/{live_id} Periksa status siaran langsung
- DAPATKAN /live/v1/lives/{live_id}/recording Rekaman kueri (ketika berhasil_rtc.enable_recording=true)
- POST /tools/v2/files/uploads Upload tiga langkah langkah 1 (dapatkan put_url)
- PUT {put_url} unggahan tiga langkah langkah 2 (penyimpanan objek langsung, tanpa header otentikasi)
- PUT /tools/v2/files/uploads/{id}/finish Upload tiga langkah langkah 3 (etag → ssupload tautan pendek)
- /live/v1/action-libraries(+/{id}/actions) manajemen perpustakaan tindakan

Otentikasi: Otorisasi: Token vda_xxx (diperlukan kecuali PUT pada langkah 2).
"""
from __future__ import annotations

import base64
import pathlib

import httpx

try:
    import certifi
    _VERIFY = certifi.where()
except Exception:
    _VERIFY = True

CONF: dict = {}
_client: httpx.AsyncClient | None = None


def configure(vidu_conf: dict) -> None:
    global CONF, _client
    CONF = vidu_conf or {}
    _client = None


def _http() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(verify=_VERIFY, timeout=httpx.Timeout(30.0))
    return _client


def _headers() -> dict:
    return {"Authorization": f"Token {CONF['api_key']}", "Content-Type": "application/json"}


def _url(path: str) -> str:
    return f"https://{CONF.get('host', 'api.vidu.cn')}{path}"


async def close() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


async def _check(r: httpx.Response) -> dict:
    if r.status_code >= 400:
        # Pertahankan isi respons: 400 {"code":..., "message":...} sehingga Anda dapat memahami siapa yang telah ditolak.
        raise RuntimeError(f"Vidu HTTP {r.status_code}: {r.text[:500]}")
    return r.json()


async def create_component(body: dict, timeout: float = 120) -> dict:
    r = await _http().post(_url(CONF.get("create_path", "/live/s_avatar/component")),
                           headers=_headers(), json=body, timeout=timeout)
    return await _check(r)


async def get_live(live_id: str, timeout: float = 8) -> dict:
    r = await _http().get(_url(f"/live/v1/lives/{live_id}"), headers=_headers(), timeout=timeout)
    return await _check(r)


async def get_recording(live_id: str, timeout: float = 15) -> dict:
    r = await _http().get(_url(f"/live/v1/lives/{live_id}/recording"),
                          headers=_headers(), timeout=timeout)
    return await _check(r)


async def list_lives(page: int = 0, size: int = 20, timeout: float = 8) -> dict:
    """Daftar sesi historis di bawah akun (termasuk sesi versi komponen): live_id/status/time, dll."""
    r = await _http().get(_url("/live/v1/lives"), headers=_headers(),
                          params={"pager.page": page, "pager.pagesz": size},
                          timeout=timeout)
    return await _check(r)


async def credits(timeout: float = 8) -> dict:
    r = await _http().get(_url("/ent/v2/credits"), headers=_headers(),
                          params={"show_detail": "false"}, timeout=timeout)
    return await _check(r)


# ---------- Unggah tiga langkah (gambar → ssupload tautan pendek, digunakan untuk membuat sesi image_uri) ----------

async def upload_bytes(content: bytes, content_type: str) -> str:
    sess = await _check(await _http().post(_url("/tools/v2/files/uploads"),
                                           headers=_headers(),
                                           json={"scene": "vidu"}, timeout=60))
    fid, put_url = sess["id"], sess["put_url"]
    r = await _http().put(put_url, content=content, headers={"Content-Type": content_type},
                          timeout=300)
    r.raise_for_status()
    etag = r.headers.get("etag", "").strip('"')
    if not etag:
        raise RuntimeError("PUT berhasil tetapi tidak ada tanggapan etag")
    fin = await _http().put(_url(f"/tools/v2/files/uploads/{fid}/finish"),
                            headers=_headers(), json={"etag": etag}, timeout=60)
    if fin.status_code >= 400:
        raise RuntimeError(f"finish {fin.status_code}: {fin.text[:300]}")
    return fin.json().get("uri") or f"ssupload:?id={fid}"


async def upload_file(path: str, content_type: str = "") -> str:
    p = pathlib.Path(path)
    ctype = content_type or {
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(p.suffix.lower(), "application/octet-stream")
    return await upload_bytes(p.read_bytes(), ctype)


def b64_data_uri(data: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode()


# ---------- Pustaka aset gambar (versi real-time dari titik akhir yang sama /live/v1/avatar) ----------

async def list_avatars(page: int = 0, size: int = 100, timeout: float = 8) -> dict:
    r = await _http().get(_url("/live/v1/avatars"), headers=_headers(),
                          params={"pager.page": page, "pager.pagesz": size},
                          timeout=timeout)
    return await _check(r)


async def create_avatar(image_uri: str, name: str = "", timeout: float = 300) -> dict:
    """Gambar (tautan pendek ssupload) → Aset avatar digital. S2: Gambar satu orang saja sudah cukup; platform aset yang dibuat dengan gambar tersebut akan dihapus secara otomatis setelah 90 hari."""
    body: dict = {"image_uri": image_uri}
    if name:
        body["name"] = name
    r = await _http().post(_url("/live/v1/avatars"), headers=_headers(),
                           json=body, timeout=timeout)
    return await _check(r)


async def delete_avatar(avatar_id: str, timeout: float = 30) -> dict:
    r = await _http().delete(_url(f"/live/v1/avatars/{avatar_id}"),
                             headers=_headers(), timeout=timeout)
    return await _check(r)


# ---------- Pustaka tindakan (buat sesi referensi action.library_id) ----------

async def list_action_libraries(page: int = 0, size: int = 100) -> dict:
    r = await _http().get(_url("/live/v1/action-libraries"), headers=_headers(),
                          params={"pager.page": page, "pager.pagesz": size}, timeout=8)
    return await _check(r)


async def create_action_library(name: str, description: str = "") -> dict:
    body = {"name": name}
    if description:
        body["description"] = description
    r = await _http().post(_url("/live/v1/action-libraries"), headers=_headers(),
                           json=body, timeout=30)
    return await _check(r)


async def delete_action_library(lib_id: str) -> dict:
    r = await _http().delete(_url(f"/live/v1/action-libraries/{lib_id}"),
                             headers=_headers(), timeout=30)
    return await _check(r)


async def list_actions(lib_id: str, page: int = 0, size: int = 100) -> dict:
    r = await _http().get(_url(f"/live/v1/action-libraries/{lib_id}/actions"),
                          headers=_headers(),
                          params={"pager.page": page, "pager.pagesz": size}, timeout=8)
    return await _check(r)


async def create_action(lib_id: str, name: str, description: str) -> dict:
    """Tambahkan tindakan: nama 1..20 kata, deskripsi 5..500 kata (server akan menulis ulang terlebih dahulu dan kemudian menyimpannya dalam database, yang akan memakan waktu beberapa detik)."""
    r = await _http().post(_url(f"/live/v1/action-libraries/{lib_id}/actions"),
                           headers=_headers(),
                           json={"name": name, "description": description}, timeout=120)
    return await _check(r)


async def delete_action(lib_id: str, action_id: str) -> dict:
    r = await _http().delete(_url(f"/live/v1/action-libraries/{lib_id}/actions/{action_id}"),
                             headers=_headers(), timeout=30)
    return await _check(r)
