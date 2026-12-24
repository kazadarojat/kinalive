"""Jembatan FastAPI: Halaman Tahap + Sesi/Obrolan/putar audio/Pengaturan/Perutean Perpustakaan Tindakan. Kuncinya hanya pada proses ini, bukan pada browser.

Ikhtisar titik akhir:
 Halaman DAPATKAN /halaman tahap panggung
 Sesi POST /api/live/start Buat sesi versi komponen + conn_init (dapat memiliki parameter penimpaan)
 DAPATKAN /api/live/status?since=N status + subtitel tambahan
 POST /api/live/stop tutup telepon
 POST /api/interupsi interupsi (tipe7)
 Dialog POST /api/chat {content} Pengguna → LLM → TTS → kirim audio (secara otomatis mengganggu putaran sebelumnya)
 POST /api/llm/reset Hapus memori percakapan
 Buka POST /api/say {text} Pembukaan langsung (TTS)
 POST /api/say/file {file_name} putar audio file di direktori audio
 DAPATKAN daftar direktori audio /api/tts/files
 POST /api/tts/upload Upload file audio ke direktori putar audio (multipart)
 Suara GET /api/tts/voices Daftar preset suara
 POST /api/tts/voice {name} nada bersemangat (efektif segera, persisten)
 POST /api/tts/preview {text} preview (kembali ke wav, jangan masuk sesi)
 Pengaturan GET/POST /api/settings Baca (desensitisasi)/pembaruan penggabungan mendalam config.json
 POST /api/settings/reload Paksa membaca ulang setelah modifikasi manual eksternal pada config.json
 Pustaka tindakan GET/POST /api/actions/libs list/new; .../daftar tindakan/baru
 Lainnya DAPATKAN saldo Poin /api/credits
"""
from __future__ import annotations

import asyncio
import subprocess
import base64
import pathlib
import re
import shutil
import sys
import time

_FILE_RE = re.compile(r"^[^\\/]+$")          # Nama file putar audio: hanya nama file biasa yang diperbolehkan (traversal anti-direktori)

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel

from . import config as appconf
from . import logging_setup
from . import dm_router
from . import koubo as _koubo
from .engine import Engine
from .tts import audio
from .tts import build as build_tts
from .tts import provider_name as tts_provider
from .vidu import client as vu

# Penempatan log (harus sebelum instanisasi mesin): Lokasi kecelakaan (tumpukan lengkap/alasan pemutusan sambungan) tidak lagi hanya tersisa di sana
# Di jendela konsol yang diperkecil → logs/bridge.log, gunakan tools/watch-bridge-log.ps1 untuk mengikuti layar.
LOG_PATH = logging_setup.attach()

ROOT = pathlib.Path(__file__).resolve().parent.parent
STAGE = ROOT / "stage"

app = FastAPI(title="vidu-dh-s2-component")
app.include_router(_koubo.router)   # Meja kerja siaran lisan (segmentasi/sintesis segmen/siaran berkelanjutan)
engine = Engine()
_koubo.init(engine)
# Callback ketika tindakan** benar-benar dikeluarkan** (16-10-2026): Registrasi langsung manual dipicu oleh callback mesin, bukan oleh
# "Terima dan daftarkan" di /api/cmd - titik-titik yang terhubung di jendela bernyanyi akan dibatasi dan digabungkan, dan penyorotan/log efek khusus harus tercermin
# Yang sebenarnya dikirim ke Vidu (jika tidak, layar menyala 10 kali dan dia hanya menyala 3 kali).
engine.on_action_fire = dm_router.note_manual

# ── komentar live → Perintah perutean pemicu otomatis (Tahap B): Pencocokan lokal T0 / kompiler T2 / bilah konfirmasi / Top10 ──
async def _fetch_action_names() -> list[str]:
    """Sumber kosakata dinamis dm_router: semua nama tindakan dari perpustakaan tindakan (perpustakaan bawaan yang dibuat sendiri) dibawa oleh koneksi."""
    _configure_vu()
    libs = await vu.list_action_libraries()
    items = libs.get("items") or []
    lib_id = str((appconf.load().get("action") or {}).get("library_id") or "")
    lib = next((l for l in items if str(l.get("id")) == lib_id), None) or (items[0] if items else {})
    if not lib:
        return []
    acts = await vu.list_actions(str(lib.get("id")))
    return [a.get("name") for a in (acts.get("items") or []) if a.get("name")]

dm_router.init(engine, fetch_names=_fetch_action_names,
               conf_get=lambda: (appconf.load().get("danmaku_cmd") or {}))

_credits_state: dict = {"remain": None, "start": None, "spent": 0, "at": 0.0}


async def _credits_loop() -> None:
    """Polling poin Vidu (2026-11-01): Periksa saldo setiap stats.credits_poll_s detik.

 Konsumsi game ini = saldo di awal siaran - saldo saat ini; start hanya dicatat selama periode live.
    """
    while True:
        try:
            c = (appconf.load().get("stats") or {})
            interval = max(30, int(c.get("credits_poll_s") or 60))
            if engine.phase != "live":
                await asyncio.sleep(5)
                continue
            # Siaran pertama: ambil baseline secepatnya (2 detik), lalu tekan interval
            await asyncio.sleep(2 if _credits_state.get("start") is None else interval)
            _configure_vu()
            try:
                r = await vu.credits()
            except Exception as e:                      # noqa: BLE001
                _credits_state["err"] = str(e)[:120]
                continue
            rem = None
            for x in (r.get("remains") or []):
                if x.get("credit_remain") is not None:
                    rem = int(x["credit_remain"]); break
            if rem is None:
                continue
            if _credits_state.get("start") is None:
                _credits_state["start"] = rem
            _credits_state.update({"remain": rem, "at": time.time(),
                                   "spent": max(0, int(_credits_state["start"]) - rem),
                                   "err": ""})
        except asyncio.CancelledError:
            raise
        except Exception:                                # noqa: BLE001
            await asyncio.sleep(10)


@app.on_event("startup")
async def _dmcmd_startup():
    await dm_router.start()
    asyncio.create_task(_tts_cache_gc_loop())
    asyncio.create_task(_tts_health_loop())
    asyncio.create_task(_credits_loop())          # Jajak pendapat poin Vidu (2026-11-01)


# ══════════════════════ Pengawas Memori Video TTS (29-10-2026) ══════════════════════
# Latar Belakang: Setelah OmniVoice berjalan dalam waktu lama, memori video meningkat dari 5,2 GB menjadi 15,7/16,3 GB (terutama terlihat jelas setelah berulang kali mengubah nada).
# Saat permainan hampir penuh, memori video perlu dipindahkan setiap kali disintesis → akan ada jeda sesekali selama 9~35 detik (sepertinya dia tiba-tiba berhenti berbicara).
# Penanggulangan: Periksa secara berkala ① Penggunaan memori video ② Beberapa kali sintesis terakhir, jika ada yang melebihi standar → Mulai ulang OmniVoice di WSL.
# Gunakan hanya saat "dia tidak sedang berbicara atau bernyanyi", dengan efek menenangkan, dan jangan pernah menyela pembicaraan.

OMNI_RESTART_PS1 = r"<direktori jembatan suara>\start-omnivoice-wsl.ps1"
OMNI_WSL_DISTRO = "Ubuntu-22.04"


def _health_cfg() -> dict:
    tts_conf = appconf.load().get("tts") or {}
    c = (tts_conf.get("health") or {})
    # TTS asli (misalnya/edge/mlx) tidak memiliki "proses mesin" yang dapat dimulai ulang, dan pengawas tidak ada artinya bagi mereka → langsung nonaktifkan
    native = str(tts_conf.get("provider") or "").strip().lower() in (
        "say", "macos", "edge", "edge-tts", "mlx", "mlx-audio")
    return {
        "enabled": bool(c.get("enabled", True)) and not native,
        "check_sec": int(c.get("check_sec", 60) or 60),
        "vram_mb_max": int(c.get("vram_mb_max", 15800) or 15800),
        "slow_ms": int(c.get("slow_ms", 4000) or 4000),
        "slow_n": int(c.get("slow_n", 3) or 3),
        "cooldown_sec": int(c.get("cooldown_sec", 900) or 900),
    }


def _vram_used_mb():
    """nvidia-smi membaca memori video (MiB). Jika tidak dapat dibaca, Tidak Ada yang dikembalikan (jangan salah menilai).
 29-10-2026: PATH dalam tugas terjadwal mungkin tidak berisi System32, tambahkan jalur absolut untuk mengetahuinya dan tinggalkan log diagnostik."""
    cands = [
        ["nvidia-smi"],
        [r"C:\Windows\System32\nvidia-smi.exe"],
        [r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"],
    ]
    for exe in cands:
        try:
            r = subprocess.run(
                exe + ["--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if r.returncode != 0:
                print(f"[tts] nvidia-smi({exe[0]}) rc={r.returncode} err={r.stderr[:120]!r}",
                      flush=True)
                continue
            vals = [int(x.strip()) for x in r.stdout.splitlines() if x.strip().isdigit()]
            if vals:
                return max(vals)
            print(f"[tts] nvidia-smi({exe[0]}) Pengecualian keluaran: {r.stdout[:120]!r}", flush=True)
        except FileNotFoundError:
            continue
        except Exception as e:                          # noqa: BLE001
            print(f"[tts] nvidia-smi({exe[0]})Pengecualian: {type(e).__name__}: {e}", flush=True)
            continue
    return None


def _port_open(host: str, port: int, timeout: float = 1.5) -> bool:
    import socket as _s
    try:
        with _s.create_connection((host, port), timeout=timeout):
            return True
    except Exception:                                  # noqa: BLE001
        return False


def _restart_omnivoice_sync() -> bool:
    """Matikan OmniVoice di WSL → Mulai ulang dengan skrip yang sudah jadi → Tunggu hingga 9877 siap. Blokir dan biarkan thread berjalan."""
    if sys.platform != "win32":
        # Tidak ada WSL/powershell di macOS/Linux: logika restart tidak berlaku (pengguna non-Windows memulai ulang layanan sendiri)
        print("[tts] Lingkungan non-Windows, lewati restart otomatis OmniVoice", flush=True)
        return False
    print("[tts] ♻ Mulai memulai ulang OmniVoice(WSL)…", flush=True)
    try:
        subprocess.run(["wsl", "-d", OMNI_WSL_DISTRO, "--", "bash", "-c",
                        "pkill -f demo_flashinfer.py"],
                       capture_output=True, timeout=25,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception as e:                              # noqa: BLE001
        print(f"[tts] Gagal menghentikan proses lama (lanjutkan ke pull up): {type(e).__name__}: {e}", flush=True)
    time.sleep(2)
    try:
        subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                          "-WindowStyle", "Hidden", "-File", OMNI_RESTART_PS1],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception as e:                              # noqa: BLE001
        print(f"[tts] Gagal menarik skrip: {type(e).__name__}: {e}", flush=True)
        return False
    for _ in range(90):                                 # Hingga tahun 180an
        if _port_open("127.0.0.1", 9877):
            time.sleep(2)
            return True
        time.sleep(2)
    return False


async def _tts_health_loop():
    """Lihat instruksi di atas. Statusnya tertulis di engine.tts_health, diekspos melalui /api/live/status."""
    print("[tts] Pengawasan telah dimulai (inspeksi akan dimulai setelah 45 detik)", flush=True)
    await asyncio.sleep(45)                              # Jangan terburu-buru menilai saat memulai
    while True:
        cfg = _health_cfg()
        if not cfg["enabled"]:
            await asyncio.sleep(cfg["check_sec"])
            continue
        try:
            vram = await asyncio.to_thread(_vram_used_mb)
            tts = engine.tts
            slow = tts.slow_recent(cfg["slow_ms"], cfg["slow_n"])
            recent = list(tts.recent_ms)[-cfg["slow_n"]:]
            engine.tts_health.update({
                "vram_mb": vram,
                "last_slow_ms": (max(recent) if recent else None),
                "restarts": getattr(tts, "restart_count", 0),
                "last_restart_at": getattr(tts, "last_restart_at", 0) or None,
            })
            fails = getattr(tts, "fail_streak", 0)
            # 29-10-2026 Pengukuran sebenarnya: Saat memori video 15,3 GB/16,3 GB, sintesisnya masih hanya 1,5 detik → **Memori video lebih tinggi tidak sama dengan kartu**,
            # Oleh karena itu, kriteria utamanya adalah "kelambatan terus menerus/kegagalan terus menerus", dan memori video hanya mencapai batas atas (default 15800MB).
            over = vram is not None and vram >= cfg["vram_mb_max"]
            if over or slow or fails >= 3:
                print(f"[tts] Inspeksi vram={vram}MB slow={slow} fails={fails}", flush=True)
            elif int(time.time()) % 1800 < cfg["check_sec"]:
                print(f"[tts] Inspeksi (reguler) vram={vram}MB slow={slow}", flush=True)
            if not (over or slow or fails >= 3):
                engine.tts_health["state"] = "ok"
                engine.tts_health["note"] = ""
                await asyncio.sleep(cfg["check_sec"])
                continue
            since = time.time() - (getattr(tts, "last_restart_at", 0) or 0)
            if since < cfg["cooldown_sec"]:
                engine.tts_health["state"] = "throttled"
                engine.tts_health["note"] = f"Perlu dimulai ulang namun sedang pendinginan ({int(since)}s/{cfg['cooldown_sec']}s)"
                await asyncio.sleep(cfg["check_sec"])
                continue
            if engine._speaking_now() or engine._song_playing or engine._chat_busy:
                engine.tts_health["state"] = "deferred"
                engine.tts_health["note"] = "Dia sedang berbicara/bernyanyi, tunggu sampai dia bebas dan mulai kembali"
                await asyncio.sleep(15)
                continue
            why = []
            if over:
                why.append(f"Memori video {vram}MB >= {cfg['vram_mb_max']}")
            if slow:
                why.append(f"Baru-baru ini {cfg['slow_n']} Sintesis kedua > {cfg['slow_ms']}ms")
            if fails >= 3:
                why.append(f"terus menerus {fails} Sintesis gagal")
            reason = "; ".join(why)
            print(f"[tts] ⚠ Memicu restart otomatis OmniVoice: {reason}", flush=True)
            engine.tts_health["state"] = "restarting"
            engine.tts_health["note"] = reason
            ok = await asyncio.to_thread(_restart_omnivoice_sync)
            tts.restart_count = getattr(tts, "restart_count", 0) + 1
            tts.last_restart_at = time.time()
            tts.recent_ms.clear()
            try:
                tts._reset_client()
            except Exception:                            # noqa: BLE001
                pass
            engine.tts_health.update({
                "state": "ok" if ok else "error",
                "restarts": tts.restart_count,
                "last_restart_at": tts.last_restart_at,
                "note": "Dimulai ulang" if ok else "Gagal memulai ulang",
            })
            print(f"[tts] {'✅ OmniVoice telah dimulai ulang' if ok else '❌ OmniVoice gagal memulai ulang'}", flush=True)
            try:
                engine.tr_add("sys", (f"♻ Layanan TTS telah pulih dan dimulai kembali ({reason})" if ok
                                      else "❌ Layanan TTS gagal restart, silakan periksa secara manual"))
            except Exception:                            # noqa: BLE001
                pass
            await asyncio.sleep(60)
        except Exception as e:                           # noqa: BLE001
            print(f"[tts] Pengecualian pengawas (diabaikan): {type(e).__name__}: {e}", flush=True)
            await asyncio.sleep(cfg["check_sec"])


async def _tts_cache_gc_loop():
    """Pembersihan cache klien Gradio (lihat omnivoice.sweep_client_cache untuk detailnya).
 Hapus sekali saat startup dan setiap 30 menit setelahnya. Mengapa kita tidak bisa hanya mengandalkan penghapusan satu per satu setelah sintesis:
 `%TEMP%\\gradio` dan D:\\speech-to-speech jembatan ucapan (8765)** berbagi direktori yang sama**,
 Kami tidak memiliki kesempatan untuk menghapus wav yang diunduh → Berikut ini rinciannya berdasarkan usia (>2 jam). Overhead: Jalan direktori setiap 30 menit."""
    from .tts import omnivoice as _ov
    while True:
        try:
            n = await asyncio.to_thread(_ov.sweep_client_cache, 7200)
            if n:
                print(f"[tts] Bersihkan cache klien gradio: {n} file yang lebih lama dari 2 jam", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[tts] Pengecualian pembersihan cache (diabaikan): {type(e).__name__}: {e}", flush=True)
        await asyncio.sleep(1800)

print(f"[bridge] BUILD = {engine.BUILD} (Versi kode dimuat oleh proses; jembatan harus dimulai ulang setelah mengubah kode agar dapat diterapkan)", flush=True)
if LOG_PATH:
    print(f"penempatan log [jembatan] = {LOG_PATH}", flush=True)


def _configure_vu() -> None:
    """Suntikkan konfigurasi saat ini (termasuk kunci setelah peralihan) ke klien Vidu - sesuaikan setiap kali sebelum membuka antarmuka platform.
 Aset/poin juga dapat diperiksa dalam keadaan menganggur, dan peralihan kunci segera berlaku pada antarmuka kueri."""
    vu.configure(appconf.load().get("vidu") or {})

NO_CACHE = {"Cache-Control": "no-cache, no-store, must-revalidate"}


def err(status: int, msg: str) -> HTTPException:
    return HTTPException(status, msg)


# ─────────────────────────── Halaman ───────────────────────────

@app.get("/")
async def index():
    return RedirectResponse("/stage")


@app.get("/stage")
async def stage():
    return FileResponse(STAGE / "index.html", headers=NO_CACHE)


@app.get("/api/health")
async def health():
    """build = versi kode yang dimuat oleh proses saat ini - konfirmasikan "apakah perubahan benar-benar berlaku/apakah jembatan perlu dimulai ulang".
 Empat item terakhir adalah pengumpulan bukti "intermiten/intermiten" di bidang ini (10-10-2026): pada tahap mana terjadi gangguan aliran."""
    sig = engine.sig
    return {"ok": True, "ts": time.time(), "phase": engine.phase,
            "build": engine.BUILD,
            "song_playing": engine._song_playing,
            "chat_busy": engine._chat_busy,
            "danmaku_pending": len(engine._dan_vipq) + (1 if engine._dan_latest else 0),
            "audio_owner": "busy" if (engine._audio_owner and not engine._audio_owner.done()) else "free",
            "feed_lag_n": engine._feed_lag_n,
            "ended": engine.ended,
            "ws": (sig.stats() if sig else None),
            "close_info": (getattr(sig, "close_info", {}) or None) if sig else None,
            "log": str(LOG_PATH) if LOG_PATH else None}


# ────────────────────────── Percakapan ────────────────────────────

class StartBody(BaseModel):
    model: str | None = None
    avatar_id: str | None = None
    image_uri: str | None = None
    mode: str | None = None            # managed | customer
    managed_provider: str | None = None
    customer_provider: str | None = None
    channel_id: str | None = None


@app.post("/api/live/start")
async def live_start(body: StartBody | None = None):
    _credits_state.update({"start": None, "spent": 0, "remain": None})   # Game baru: pengaturan ulang poin dasar
    try:
        return await engine.start((body.model_dump(exclude_none=True) if body else {}))
    except RuntimeError as e:
        engine.tr_add("sys", f"Pengaktifan gagal: {e}")
        raise err(502, str(e)) from e


@app.get("/api/live/status")
async def live_status(since: int = -1):
    st = engine.status(since)
    # Alur perintah (14-10-2026): Efek khusus "perintah aksi" di kanan tengah halaman panggung - disederhanakan dari komentar live
    # Instruksi ditampilkan secara bergulir, dan instruksi yang terakhir dieksekusi disorot dan diperbesar + hadiah kecil. Hanya baca, tidak memengaruhi tautan utama mana pun.
    try:
        st["dm_feed"] = dm_router.cmd_feed()
    except Exception:                                # noqa: BLE001
        st["dm_feed"] = {"last": {}, "recent": []}
    st = st
    try:
        st.setdefault('stats', {})['credits'] = dict(_credits_state)
    except Exception:
        pass
    return st


@app.post("/api/live/stop")
async def live_stop():
    return await engine.stop("user_end")


# ??

class RecordBody(BaseModel):
    enabled: bool


@app.get("/api/record")
async def record_get():
    """Beralih status + kemajuan perekaman dan pemutaran sesi saat ini. Peralihan mengambil konfigurasi (berlaku saat Anda terhubung lagi), dan kemajuannya mengambil status mesin secara real-time."""
    conf = appconf.load().get("rtc") or {}
    return {"enabled": bool(conf.get("managed_recording")),
            "record_dir": conf.get("record_dir") or "",
            "state": dict(engine.record)}


@app.post("/api/record")
async def record_set(body: RecordBody):
    """Mengaktifkan/menonaktifkan perekaman server. ⚠ Ini hanya berlaku ketika sesi dibuat - peralihan selama siaran langsung tidak akan berlaku hingga sesi berikutnya."""
    appconf.patch({"rtc": {"managed_recording": bool(body.enabled)}})
    conf = appconf.load().get("rtc") or {}
    return {"ok": True, "enabled": bool(conf.get("managed_recording")),
            "note": "Disimpan; jika game saat ini terhubung, itu akan berlaku di game berikutnya"}


class RecordFetchBody(BaseModel):
    live_id: str = ""


@app.post("/api/record/fetch")
async def record_fetch(body: RecordFetchBody | None = None):
    """Menarik kembali rekaman secara manual (digunakan ketika batas waktu tunggu otomatis habis/hilang). Jika live_id tidak lolos, yang terbaru akan digunakan."""
    lid = (body.live_id if body else "") or ""
    return await engine.fetch_recording(lid)


@app.post("/api/interrupt")
async def interrupt():
    return await engine.interrupt()


@app.post("/api/cmd/clear")
async def cmd_clear():
    """Hapus hanya antrean tindakan yang tertunda (jangan menyela apa yang sedang dibicarakan)."""
    return {"ok": True, "cleared": engine.clear_actions()}


@app.post("/api/cmd/stop")
async def cmd_stop():
    """Hentikan tindakan: hapus antrian + type7 untuk menghentikan siaran saat ini."""
    return await engine.act_interrupt()


@app.post("/api/act/interrupt")
async def act_interrupt():
    """⏹ Interupsi tindakan saat ini: kosongkan antrian yang akan dieksekusi + hentikan apa yang Anda pikirkan (tindakan yang telah disiarkan di Vidu tidak dapat dibatalkan)."""
    try:
        return await engine.act_interrupt()
    except Exception as e:                          # noqa: BLE001
        raise err(409, f"Interupsi gagal: {type(e).__name__}: {str(e)[:160]}") from e


# ───────────────────────────Dialog ───────────────────────────

class ChatBody(BaseModel):
    content: str


@app.post("/api/chat")
async def chat(body: ChatBody):
    try:
        return await engine.chat(body.content)
    except RuntimeError as e:
        raise err(409, str(e)) from e


class CmdBody(BaseModel):
    text: str
    silent: bool = False      # Performa acak (17-10-2026): tanpa streaming subtitle/tanpa efek khusus/tidak termasuk Top10


@app.post("/api/cmd")
async def vidu_cmd(body: CmdBody):
    """Perintah pintasan akses langsung ke Vidu (tipe 9): tanpa melalui LLM/TTS/antrian, dia melakukan tindakan secara diam-diam.
 ⭐ Jalur manual tidak tunduk pada batasan gerbang waktu apa pun (disetujui pengguna pada 13-10-2026).
 ⭐ 16-10-2026: Di jendela bernyanyi, sisi mesin melakukan "interval minimum + penggabungan prioritas terbaru" (untuk mencegah simpanan antrian Vidu
 → Gejala "Terjebak dalam satu tindakan dan terus melakukannya"); Nilai yang dikembalikan dengan `deferred=True` berarti tindakan ini telah digabungkan/diantrekan.
 Registrasi manual (note_manual: penyorotan efek khusus + log) telah diubah menjadi panggilan balik on_action_fire mesin.
 Menyala pada saat sebenarnya dipancarkan (lihat `engine.on_action_fire = ...` di bagian atas file).
 ⭐ 17-10-2026: `silent=True` (kinerja acak) → source="random": tidak ada aliran subtitle yang ditulis, tidak ada efek khusus yang dipanggil kembali,
 Belum termasuk 10 Teratas - pemirsa tidak akan melihat sekumpulan nama tindakan acak di layar."""
    try:
        if body.silent:
            return await engine.cmd(body.text, source="random")
        r = await engine.cmd(body.text, source="manual")
        dm_router.count(body.text)          # Hitungan 10 teratas: poin tangan/kotak masukan langsung/strip konfirmasi semuanya dikumpulkan di sini
        return r
    except RuntimeError as e:
        raise err(409, str(e)) from e


class DmToggleBody(BaseModel):
    enabled: bool | None = None
    mode: str | None = None


@app.post("/api/dmcmd/toggle")
async def dmcmd_toggle(body: DmToggleBody):
    """Secara otomatis mencocokkan sakelar/mode (konfirmasi|otomatis). Mati = memulihkan poin tangan murni (keputusan pengguna pada 12-10-2026)."""
    return {"ok": True, "state": dm_router.set_config(enabled=body.enabled, mode=body.mode)}


@app.get("/api/dmcmd/state")
async def dmcmd_state():
    """Ganti status + Top10 (hari terakhir) + daftar konfirmasi tertunda (bilah konfirmasi jajak pendapat ini)."""
    return dm_router.state()


class DmIdBody(BaseModel):
    id: int


@app.post("/api/dmcmd/confirm")
async def dmcmd_confirm(body: DmIdBody):
    ok = dm_router.confirm(body.id)
    if not ok:
        raise err(404, "Barang yang akan dikonfirmasi tidak ada atau telah habis masa berlakunya")
    return {"ok": True}


@app.post("/api/dmcmd/dismiss")
async def dmcmd_dismiss(body: DmIdBody):
    return {"ok": dm_router.dismiss(body.id)}


@app.post("/api/llm/reset")
async def llm_reset():
    engine.llm.reset_history()
    return {"ok": True}


# ─────────────────────────── Berbicara secara langsung / putar audio ──────────────────────────

class SayBody(BaseModel):
    text: str


@app.post("/api/say")
async def say(body: SayBody):
    try:
        return await engine.say_text(body.text)
    except RuntimeError as e:
        raise err(409, str(e)) from e


class SayFileBody(BaseModel):
    file_name: str
    script: str = ""


@app.post("/api/say/file")
async def say_file(body: SayFileBody):
    try:
        return await engine.say_file(body.file_name, body.script)
    except RuntimeError as e:
        raise err(409, str(e)) from e


def _files_dir() -> pathlib.Path:
    d = pathlib.Path((appconf.load().get("tts") or {}).get(
        "files_dir", str(ROOT / "audio")))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _song_dirs() -> list[pathlib.Path]:
    return [pathlib.Path(d) for d in ((appconf.load().get("tts") or {}).get("song_dirs") or [])
            if d]


def _song_files() -> list[pathlib.Path]:
    """Satu lagu ditambahkan ke daftar putar (30-10-2026): Jika Anda tidak ingin memasang seluruh direktori, tambahkan file tertentu ke tts.song_files."""
    raw = ((appconf.load().get("tts") or {}).get("song_files") or [])
    return [pathlib.Path(x) for x in raw if x]


@app.get("/api/tts/files")
async def tts_files():
    """files_dir + song_dirs koleksi lengkap; file song_dirs ditandai dengan lib (playlist read-only, upload/penghapusan masih terbatas pada files_dir)."""
    d = _files_dir()
    items = []
    seen = set()
    for f in sorted(d.iterdir()):
        if f.is_file() and f.suffix.lower() in _AUDIO_EXTS:
            items.append({"name": f.name, "size": f.stat().st_size,
                          "mtime": int(f.stat().st_mtime), "lib": "main"})
            seen.add(f.name)
    for sd in _song_dirs():
        if not sd.is_dir():
            continue
        for f in sorted(sd.iterdir()):
            if f.is_file() and f.suffix.lower() in _AUDIO_EXTS and f.name not in seen:
                items.append({"name": f.name, "size": f.stat().st_size,
                              "mtime": int(f.stat().st_mtime), "lib": sd.name})
                seen.add(f.name)
    # Pemasangan file tunggal (tts.song_files): hanya menerima file bernama, tidak melibatkan file lain di direktori yang sama
    for sf in _song_files():
        if sf.is_file() and sf.suffix.lower() in _AUDIO_EXTS and sf.name not in seen:
            items.append({"name": sf.name, "size": sf.stat().st_size,
                          "mtime": int(sf.stat().st_mtime), "lib": sf.parent.name})
            seen.add(sf.name)
    return {"dir": str(d), "files": items}


_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".webm"}


def _clean_upload_name(raw: str) -> str:
    """Cobalah untuk mengembalikan nama file asli sebanyak mungkin; menangani empat bentuk:
 1. Browser FormData nama file UTF-8 normal (langsung tersedia)
 2. Kata-kata RFC 2047 (PowerShell 5.1 -Bentuk terukur): =?utf-8?B?<base64>?=
 3. RFC5987: nama file*=utf-8''%E7%82%B9...
 4. __utf-8_B_<base64>__ kemasan (beberapa varian klien, / dan = di base64 digantikan oleh _)
 Jika tidak dapat dipulihkan, nama stempel waktu akan dikembalikan, memastikan bahwa itu akan selalu menjadi nama file audio yang sah."""
    import base64 as _b64
    import urllib.parse as _up
    name = (raw or "").strip()
    m = re.match(r"=\?([\w-]+)\?[Bb]\?([^?]*)\?=$", name)
    if m:
        try:
            dec = _b64.b64decode(m.group(2)).decode(m.group(1).lower(), "replace")
            if dec and dec.isprintable():
                name = dec
        except Exception:
            pass
    m = re.search(r"utf-8''([^;\s]+)", name, re.I)
    if m:
        name = _up.unquote(m.group(1))
    else:
        m = re.match(r"__utf-8_B_(.+?)_{0,4}$", name)
        if m:
            inner = m.group(1)
            for cand in (inner, inner.replace("_", "/")):
                try:
                    pad = cand + "=" * (-len(cand) % 4)
                    dec = _b64.b64decode(pad).decode("utf-8")
                    if dec and dec.isprintable() and not dec.startswith("__utf-8"):
                        name = dec
                        break
                except Exception:
                    continue
    name = re.sub(r"[^\w.\-\u4e00-\u9fff]", "_", pathlib.Path(name).name).strip("_")
    if not name:
        name = f"clip-{int(time.time())}"
    if pathlib.Path(name).suffix.lower() not in _AUDIO_EXTS:
        name += ".wav"           # Jika ekstensi hilang, gantilah; ffmpeg menerjemahkan kode berdasarkan konten dan tidak melihat ekstensi.
    return name


@app.post("/api/tts/upload")
async def tts_upload(files: list[UploadFile] = File(...)):
    """Unggahan batch: <input multiple>/direktori webkit browser memasukkan semuanya ke dalam kolom file."""
    results = []
    for uf in files:
        name = _clean_upload_name(uf.filename or "")
        data = await uf.read()
        if len(data) > 200 * 1024 * 1024:
            results.append({"file_name": name, "ok": False, "error": "File terlalu besar (>200MB)"})
            continue
        (_files_dir() / name).write_bytes(data)
        results.append({"file_name": name, "ok": True, "size": len(data)})
    return {"ok": True, "count": sum(1 for r in results if r["ok"]), "results": results}


class ImportFolderBody(BaseModel):
    path: str


@app.post("/api/tts/import-folder")
async def tts_import_folder(body: ImportFolderBody):
    """Salin lagu-lagu dalam folder di mesin lokal ke direktori putar audio secara bertahap (temukan audio secara rekursif, masukkan, dan secara otomatis menambahkan nomor seri ke nama duplikat)."""
    src = pathlib.Path(body.path.strip().strip('"')).expanduser()
    if not src.is_dir():
        raise err(400, f"Foldernya tidak ada: {src}")
    dest_dir = _files_dir()
    found: list[pathlib.Path] = []
    for f in src.rglob("*"):
        if f.is_file() and f.suffix.lower() in _AUDIO_EXTS and not f.name.startswith("."):
            found.append(f)
    if not found:
        raise err(400, "Tidak ada file audio di folder ini (termasuk subfolder)")

    def do_copy() -> dict:
        imported = skipped = failed = 0
        errs: list[str] = []
        for f in found:
            try:
                dest = dest_dir / f.name
                n = 2
                stem, ext = f.stem, f.suffix.lower()
                while dest.exists() and dest.stat().st_size != f.stat().st_size:
                    dest = dest_dir / f"{stem} ({n}){ext}"   # File dengan nama yang sama dan ukuran berbeda → tambahkan nomor seri, file dengan nama dan ukuran yang sama → dianggap duplikat dan dilewati
                    n += 1
                    if n > 99:
                        break
                if dest.exists() and dest.stat().st_size == f.stat().st_size:
                    skipped += 1
                    continue
                shutil.copy2(f, dest)
                imported += 1
            except Exception as e:  # noqa: BLE001
                failed += 1
                if len(errs) < 5:
                    errs.append(f"{f.name}: {str(e)[:80]}")
        return {"ok": True, "imported": imported, "skipped": skipped,
                "failed": failed, "errors": errs, "dir": str(dest_dir)}

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, do_copy)


class DanmakuBody(BaseModel):
    text: str
    priority: str = "normal"        # "vip" = komentar live untuk pemberian hadiah kepada penonton (pengambilan prioritas, jaga interval VIP)
    answer_only: bool = False       # Benar = tidak membaca komentar live lagi, hanya memberikan jawaban LLM ke avatar digital (saat baki ditutup "komentar live")
    nick: str = ""                  # Nama audiens/konten/platform: Label untuk LLM (10-10-2026)
    content: str = ""
    platform: str = ""
    # ---- Penggabungan Hadiah Terima Kasih (19-10-2026): Kolektor membawa jenis=hadiah + bidang terstruktur saat memberikan hadiah, dan jendela penyimpanan di sisi jembatan ----
    kind: str = ""                  # "" Acara kado komentar live / "hadiah" biasa
    gift_item: str = ""             # Nama hadiah (bintang kecil/kartu keanggotaan grup/mobil sport...)
    gift_num: int = 1               # Kuantitas
    gift_value: int = 0             # Konversi berlian (kolektor menghitungnya dengan baik)
    say_nick: str = ""              # Kolektor telah menyingkat idenya (bagian bawah saku di sisi jembatan menyusut lagi)


@app.post("/api/danmaku")
async def danmaku(body: DanmakuBody):
    """Port penerusan kolektor komentar live: mode avatar digital host.
 · Tahap B komentar live → Perintah: Masuk ke antrian perintah (yang terbaru pertama, lompatan default 5 detik, pembatasan keputusan pengguna 13-10-2026),
 Pekerja mengambil yang terbaru dan menjalankan T0/T2 → menekan tipe diam9 / diduga memasuki bilah konfirmasi; selebihnya masih berulang + LLM.
 · Default: ulangi komentar live → lalu berikan jawaban lengkap LLM ke avatar digital
 · jawaban_hanya=benar: Tidak perlu membaca ulang, hanya berikan jawaban LLM (beri tag dengan nama audiens/platform untuk interaksi yang lebih baik)
 Selalu mengembalikan 200, hasilnya ada di lapangan (kolektor dapat meneruskannya tanpa berpikir):
 ok/antrian/alasan=idle|kosong|difilter|terbaru|vip."""
    content = body.content or body.text
    # 19-10-2026 Penggabungan hadiah terima kasih: Saat kolektor memberi hadiah, bawalah jenis=hadiah → Masuk ke jendela, jangan pergi ke jalan siaran komentar live
    if (body.kind or "").strip().lower() in ("gift", "gifts"):
        return await engine.enqueue_gift({"nick": body.nick, "say_nick": body.say_nick,
                                          "item": body.gift_item, "num": body.gift_num,
                                          "value": body.gift_value, "platform": body.platform})
    try:
        dm_router.enqueue(body.nick, content)
    except Exception:                            # noqa: BLE001
        pass
    # 19-10-2026 Tanggapan pengguna "komentar live pada kategori aksi tidak terbaca, yang lainnya sama": komentar live yang menekan perintah aksi tidak akan lagi membaca kata aslinya
    # (Aksi klik penonton terdengar seperti membaca parameter), namun tetap biarkan LLM menjawab panggilan seperti biasa → gunakan kembali saluran lama hanya-jawab.
    silent_read = False
    try:
        silent_read = dm_router.looks_like_cmd(content)
    except Exception:                            # noqa: BLE001
        silent_read = False
    return engine.enqueue_danmaku(body.text, body.priority,
                                  answer_only=bool(body.answer_only or silent_read),
                                  nick=body.nick, content=body.content,
                                  platform=body.platform)


class DeleteFileBody(BaseModel):
    file_name: str


@app.post("/api/tts/delete")
async def tts_delete(body: DeleteFileBody):
    if not _FILE_RE.match(body.file_name or ""):
        raise err(400, "nama_file adalah ilegal")
    p = _files_dir() / body.file_name
    if p.is_file():
        p.unlink()
        return {"ok": True, "deleted": body.file_name}
    raise err(404, f"Tidak ada: {body.file_name}")


# ────────────────────────── Suara ──────────────────────────

@app.get("/api/tts/voices")
async def tts_voices():
    c = appconf.load().get("tts") or {}
    voices = engine._voices()
    return {"current": c.get("voice", ""),
            "voices": [{"name": k, "label": v.get("label", k), "kind": v.get("kind")}
                       for k, v in sorted(voices.items())],
            "active_base": engine.tts.active_base()}


class VoiceBody(BaseModel):
    name: str


@app.post("/api/tts/voice")
async def tts_set_voice(body: VoiceBody):
    voices = engine._voices()
    if body.name not in voices:
        raise err(400, f"Nada tidak ada: {body.name}")
    appconf.patch({"tts": {"voice": body.name}})
    return {"ok": True, "voice": body.name}


class PreviewBody(BaseModel):
    text: str
    voice: str = ""


@app.post("/api/tts/preview")
async def tts_preview(body: PreviewBody):
    voices = engine._voices()
    preset = voices.get(body.voice) or engine._voice_preset()
    try:
        pcm = await engine.tts.synth_pcm(body.text.strip() or "Halo, ini tes suara.", preset)
    except RuntimeError as e:
        raise err(502, str(e)) from e
    return Response(content=audio.wav_bytes(pcm), media_type="audio/wav",
                    headers=NO_CACHE)


# ────────────────────────── Pengaturan ────────────────────────────

@app.get("/api/settings")
async def settings_get():
    return appconf.public()


@app.post("/api/settings")
async def settings_post(body: dict):
    merged = appconf.patch(body or {})
    # Alamat dasar TTS di mesin mengikuti konfigurasi
    c = merged.get("tts") or {}
    # Penyedia telah diubah (omnivoice ↔ say) → Ubah instance TTS, jika tidak, bridge akan berlaku setelah restart
    if getattr(engine.tts, "provider", "omnivoice") != tts_provider(c):
        engine.tts = build_tts(c)
    else:
        engine.tts.cfg_base = (c.get("omnivoice_base") or "").rstrip("/")
    return {"ok": True, "settings": appconf.public()}


@app.post("/api/settings/reload")
async def settings_reload():
    appconf.reload()
    c = appconf.load().get("tts") or {}
    if getattr(engine.tts, "provider", "omnivoice") != tts_provider(c):
        engine.tts = build_tts(c)          # Setelah mengubah config.json secara manual, penyedia yang bersemangat juga akan berpengaruh.
    return {"ok": True, "settings": appconf.public()}


# ─────────────────────────── Anggota Eksklusif (01-11-2026) ──────────────────────────
# data/patrons.json: Daftar anggota dipelihara secara manual; diteruskan oleh pembaca saat memasuki venue → memutar pidato selamat datang.

class PatronJoinBody(BaseModel):
    nick: str = ""
    uid: str = ""
    note: str = ""


class PatronsSaveBody(BaseModel):
    items: list = []


def _patrons_path() -> pathlib.Path:
    d = pathlib.Path(__file__).resolve().parent.parent / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d / "patrons.json"


def _patrons_read() -> dict:
    import json as _json
    try:
        d = _json.loads(_patrons_path().read_text(encoding="utf-8")) or {}
    except Exception:                                    # noqa: BLE001
        d = {}
    if not isinstance(d.get("items"), list):
        d["items"] = []
    return d


@app.get("/api/patrons")
async def patrons_list():
    d = _patrons_read()
    return {"ok": True, "items": d["items"], "path": str(_patrons_path()),
            "state": {"welcomed": len(engine._patron_welcomed), "count": engine._patron_welcomes}}


@app.get("/api/patrons/ids")
async def patrons_ids():
    """Untuk pembaca: hanya daftar nama panggilan (perbandingan lokal saat memasuki situs untuk menghindari penerusan acara masuk secara lengkap)."""
    items = _patrons_read()["items"]
    return {"nicks": [str(x.get("nick") or "").strip() for x in items if x.get("nick")],
            "uids": [str(x.get("uid") or "").strip() for x in items if x.get("uid")]}


@app.post("/api/patrons/save")
async def patrons_save(body: PatronsSaveBody):
    items = []
    for x in (body.items or []):
        if not isinstance(x, dict):
            continue
        nick = str(x.get("nick") or "").strip()
        if not nick:
            continue
        items.append({"nick": nick,
                      "alias": str(x.get("alias") or "").strip(),
                      "note": str(x.get("note") or "").strip(),
                      "since": str(x.get("since") or time.strftime("%Y-%m-%d"))})
    import json as _json
    _patrons_path().write_text(_json.dumps({"items": items}, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    return {"ok": True, "count": len(items)}


@app.post("/api/patron/join")
async def patron_join(body: PatronJoinBody):
    """pembaca meneruskan: Anggota dalam daftar memasuki tempat → memutar pidato selamat datang."""
    nick = (body.nick or "").strip()
    if not nick:
        raise err(400, "nama panggilannya kosong")
    items = _patrons_read()["items"]
    hit = next((x for x in items
                if str(x.get("nick") or "").strip() == nick
                or (body.uid and str(x.get("uid") or "").strip() == body.uid)), None)
    if not hit:
        return {"ok": True, "skipped": "not_patron"}
    if engine.phase != "live":
        return {"ok": True, "skipped": "idle"}
    r = await engine.welcome_patron(nick, uid=body.uid, note=body.note or hit.get("note") or "")
    return r


@app.post("/api/patron/welcome")
async def patron_welcome(body: PatronJoinBody):
    """Tes manual: Memaksakan pesan selamat datang ke nama tertentu."""
    if engine.phase != "live":
        raise err(409, "Hubungkan dulu dan coba lagi")
    return await engine.welcome_patron((body.nick or "").strip(),
                                       uid=body.uid, note=body.note)


# ────────────??
# data/choreo.json : Beberapa grup urutan tindakan + interval dalam grup + interval antar grup. Penjadwalan sisi jembatan (tidak bergantung pada halaman).

class ChoreoSaveBody(BaseModel):
    groups: list = []
    step_gap_s: float = 2.0
    group_gap_s: float = 15.0
    step_order: str = "random"     # random=acak dalam grup / pesanan=urutan


class ChoreoRunBody(BaseModel):
    group_id: str = ""


def _choreo_path() -> pathlib.Path:
    d = pathlib.Path(__file__).resolve().parent.parent / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d / "choreo.json"


def _choreo_read() -> dict:
    import json as _json
    f = _choreo_path()
    try:
        d = _json.loads(f.read_text(encoding="utf-8")) or {}
    except Exception:                                    # noqa: BLE001
        d = {}
    d.setdefault("enabled", False)
    d.setdefault("step_gap_s", 2)
    d.setdefault("group_gap_s", 15)
    d.setdefault("groups", [])
    return d


def _choreo_write(d: dict) -> dict:
    import json as _json
    _choreo_path().write_text(_json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    # Mesin melakukan pembacaan panas menurut mtime, dan membuat cache tidak valid setelah menulis.
    engine._choreo_cfg_mtime = -1.0
    return d


@app.get("/api/choreo")
async def choreo_get():
    d = _choreo_read()
    d["state"] = {
        "running": engine._choreo_enabled,
        "group": engine._choreo_group,
        "step": engine._choreo_step,
        "runs": engine._choreo_runs,
    }
    d["path"] = str(_choreo_path())
    return d


@app.post("/api/choreo/save")
async def choreo_save(body: ChoreoSaveBody):
    d = _choreo_read()
    d["groups"] = body.groups or []
    d["step_gap_s"] = max(0.5, float(body.step_gap_s or 2))
    d["group_gap_s"] = max(1.0, float(body.group_gap_s or 15))
    d["step_order"] = "order" if str(body.step_order).lower() == "order" else "random"
    _choreo_write(d)
    return {"ok": True, "groups": len(d["groups"]),
            "steps": sum(len(g.get("steps") or []) for g in d["groups"])}


@app.post("/api/choreo/start")
async def choreo_start():
    d = _choreo_read()
    groups = [g for g in (d.get("groups") or []) if (g.get("steps") or [])]
    if not groups:
        raise err(400, "Belum ada kelompok aksi dalam pengaturan tersebut. Buat yang pertama.")
    if engine.phase != "live":
        raise err(409, "Hubungkan terlebih dahulu dan kemudian mulai pengaturannya")
    if getattr(engine, "_song_random_on", False):
        pass
    engine._choreo_enabled = True
    engine._choreo_runs = 0
    engine._choreo_group = ""
    engine._choreo_step = 0
    print(f"[koreo] dimulai · {len(groups)} Grup · Dalam grup {d.get('step_gap_s')}s/antar kelompok {d.get('group_gap_s')}s",
          flush=True)
    return {"ok": True, "groups": len(groups)}


@app.post("/api/choreo/stop")
async def choreo_stop():
    engine._choreo_enabled = False
    print("[koreo] telah berhenti", flush=True)
    return {"ok": True, "runs": engine._choreo_runs}


@app.post("/api/choreo/run_once")
async def choreo_run_once(body: ChoreoRunBody):
    """Uji coba grup tertentu (tanpa memasuki loop, akan lebih mudah untuk menyesuaikan parameter)."""
    d = _choreo_read()
    g = next((x for x in (d.get("groups") or []) if str(x.get("id")) == body.group_id), None)
    if not g:
        raise err(404, f"Tidak ada kelompok aksi seperti itu: {body.group_id}")
    if engine.phase != "live":
        raise err(409, "Hubungkan terlebih dahulu lalu coba jalankan")
    gap = float(d.get("step_gap_s") or 2)
    try:
        min_gap = max(0.0, float((appconf.load().get("action") or {}).get("choreo_min_gap_s", 0)))
    except Exception:                                    # noqa: BLE001
        min_gap = 0.0
    n = 0
    loop = asyncio.get_running_loop()
    _steps = [x for x in (g.get("steps") or []) if str(x.get("cmd") or "").strip()]
    _order = str(g.get("order") or d.get("step_order") or "random").lower()
    if _order == "random" and len(_steps) > 1:
        import random as _r
        _steps = _r.sample(_steps, len(_steps))
    for st in _steps:
        text = str(st.get("cmd") or "").strip()
        if not text:
            continue
        # Konsisten dengan mode loop: interval antara dua pengiriman berturut-turut setidaknya min_gap, agar tidak menumpuk di sisi Vidu
        if min_gap > 0:
            _w = getattr(engine, "_act_last", 0.0) + min_gap - loop.time()
            while _w > 0:
                await asyncio.sleep(min(0.2, _w))
                _w = getattr(engine, "_act_last", 0.0) + min_gap - loop.time()
        try:
            await engine.cmd(text, source="choreo")
            n += 1
            print(f"[koreo] uji coba {n}/{len(g.get('steps') or [])} → {text}", flush=True)
        except Exception as e:                           # noqa: BLE001
            raise err(400, f"Tidak. {n + 1} Gagal mengirim: {str(e)[:100]}") from e
        await asyncio.sleep(max(0.3, float(st.get("gap_s") or gap)))
    return {"ok": True, "sent": n, "group": g.get("name") or g.get("id")}


# ??
# Beberapa kumpulan persona hidup berdampingan: personas/<id>.json; config.llm.persona menunjuk ke set saat ini.
# system_prompt() dari llm.py akan membacanya terlebih dahulu - tidak perlu mengubah sebagian besar prompt di konfigurasi saat mengubah karakter.

class PersonaSelBody(BaseModel):
    id: str = ""


class PersonaSaveBody(BaseModel):
    id: str = ""
    name: str = ""
    tagline: str = ""
    voice: str = ""
    avatar_note: str = ""
    system_prompt: str = ""


@app.get("/api/personas")
async def personas_list():
    from . import personas as _per
    conf = appconf.load()
    cur = _per.active_id(conf)
    items = [_per.brief(d) for d in _per.load_all()]
    act = _per.get(cur) if cur else None
    return {"ok": True, "active": cur, "items": items,
            "dir": str(_per.DIR),
            # Kata prompt lengkap dari karakter saat ini - kotak teks "sistem karakter" di pengaturan akan menampilkannya.
            # Jika tidak, llm.system_prompt global lama akan selalu ditampilkan (ditampilkan sebagai "Kina dipilih dan Kina ditulis")
            "prompt": (act or {}).get("system_prompt") or "",
            "prompt_chars": len((act or {}).get("system_prompt") or "")}


@app.post("/api/personas/select")
async def personas_select(body: PersonaSelBody):
    from . import personas as _per
    pid = (body.id or "").strip()
    d = _per.get(pid)
    if not d:
        raise err(404, f"Persona tidak ada: {pid}")
    appconf.patch({"llm": {"persona": pid}})
    print(f"[persona] beralih ke {pid} ({d.get('name')}) · {len(d.get('system_prompt') or '')} karakter", flush=True)
    # Kata cepat telah diubah → Ingatan percakapan sebelumnya tidak ada artinya, hapus untuk menghindari kebingungan.
    try:
        engine.llm.reset_history()
    except Exception:                            # noqa: BLE001
        pass
    return {"ok": True, "active": pid, "name": d.get("name"), "chars": len(d.get("system_prompt") or "")}


@app.post("/api/personas/save")
async def personas_save(body: PersonaSaveBody):
    from . import personas as _per
    try:
        d = _per.save(body.id, body.model_dump())
    except ValueError as e:
        raise err(400, str(e)) from e
    return {"ok": True, "persona": _per.brief(d)}


@app.delete("/api/personas/{pid}")
async def personas_delete(pid: str):
    from . import personas as _per
    if _per.active_id(appconf.load()) == pid:
        raise err(409, "Anda tidak dapat menghapus profil yang sedang digunakan, beralihlah ke profil lain terlebih dahulu")
    ok = _per.delete(pid)
    if not ok:
        raise err(404, f"Persona tidak ada: {pid}")
    return {"ok": True, "deleted": pid}


# ────────────────────────── Perpustakaan tindakan ────────────────────────────

@app.get("/api/actions/libs")
async def actions_libs():
    _configure_vu()                      # Kunci juga harus dimasukkan dalam keadaan idle (jika tidak, _headers KeyError: api_key → 500)
    try:
        return await vu.list_action_libraries()
    except RuntimeError as e:
        raise err(502, str(e)) from e


class LibBody(BaseModel):
    name: str
    description: str = ""


@app.post("/api/actions/libs")
async def actions_libs_create(body: LibBody):
    _configure_vu()
    try:
        return await vu.create_action_library(body.name.strip(), body.description.strip())
    except RuntimeError as e:
        raise err(502, str(e)) from e


@app.delete("/api/actions/libs/{lib_id}")
async def actions_libs_delete(lib_id: str):
    _configure_vu()
    try:
        return await vu.delete_action_library(lib_id)
    except RuntimeError as e:
        raise err(502, str(e)) from e


@app.get("/api/actions/libs/{lib_id}/actions")
async def actions_list(lib_id: str):
    _configure_vu()
    try:
        return await vu.list_actions(lib_id)
    except RuntimeError as e:
        raise err(502, str(e)) from e


class ActionBody(BaseModel):
    name: str
    description: str


@app.post("/api/actions/libs/{lib_id}/actions")
async def actions_create(lib_id: str, body: ActionBody):
    _configure_vu()
    try:
        return await vu.create_action(lib_id, body.name.strip(), body.description.strip())
    except RuntimeError as e:
        raise err(502, str(e)) from e


@app.delete("/api/actions/libs/{lib_id}/actions/{action_id}")
async def actions_delete(lib_id: str, action_id: str):
    _configure_vu()
    try:
        return await vu.delete_action(lib_id, action_id)
    except RuntimeError as e:
        raise err(502, str(e)) from e


# ─────────────────────────── Pustaka aset gambar (sama dengan versi real-time) ────────────────────────────

def _avatar_item(it: dict) -> dict:
    return {"id": str(it.get("id") or ""),
            "name": it.get("name") or ("gambar" + str(it.get("id"))[-4:]),
            "image": it.get("image_uri") or "", "status": it.get("status") or "",
            "created_at": it.get("created_at") or ""}


# ────────────────────────── Gambar referensi (operasi_prompt type11) ───────────────────────────
# 17-10-2026 Akses (catatan serah terima): Jenis pengiriman=11 dalam sesi untuk berganti pakaian/mengambil produk yang ditentukan/mengubah latar belakang,
# **Untuk sesi yang sama, 1 titik/detik tetap tidak berubah, dan tidak ada biaya tambahan untuk sinyal**. Tiga hukum besi terukur:
#   ① Berhasil **tidak ada respons** (layar akan berubah secara otomatis dalam beberapa detik), kegagalan hanya akan mengembalikan tipe=14; server **tidak menghapus duplikat** → jangan mengirim ulang
#   ② Mohon jangan mengirimkan jenis saat berganti pakaian, dan tidak boleh ada wajah di gambar**; jenis produk=objek; jenis latar belakang=latar belakang
#   ③ Ketika yang sebelumnya masih hang, saklar baru akan selalu diam dan tidak akan berpengaruh → hapus dulu lalu tunggu 15 ~ 20 detik (halaman telah melakukan ini secara otomatis)

REFS_DIR = ROOT / "refs"


def _ctype_of(p: pathlib.Path) -> str:
    import mimetypes
    return mimetypes.guess_type(str(p))[0] or "image/jpeg"


def _decode_data_url(uri: str) -> tuple[bytes, str] | None:
    """data:gambar/png;base64,xxx → (byte, ctype); bukan URL data dan mengembalikan Tidak Ada."""
    m = re.match(r"^data:(image/[\w.+-]+)?;base64,(.*)$", uri, re.S | re.I)
    if not m:
        return None
    ctype = (m.group(1) or "image/jpeg").lower()
    try:
        return base64.b64decode(m.group(2), validate=False), ctype
    except Exception:  # noqa: BLE001
        return None


class PromptImage(BaseModel):
    image_uri: str = ""      # ssupload:?id=… tautan pendek / data:image/*;base64,… / https alamat jaringan publik
    ref_name: str = ""       # Atau nama file di refs/ (unggah tautan pendek di titik akhir)
    image_id: str = ""       # Biarkan kosong untuk menghasilkan secara otomatis; tidak dapat diulangi dalam satu waktu
    kind: str = ""           # objek/latar belakang; **Silakan kosongkan untuk mengganti pakaian** (tes sebenarnya lebih stabil)
    user_text: str = ""      # Deskripsi bahasa alami sangat penting: "Pakai sweter ini di avatar digital"


class PromptBody(BaseModel):
    op_type: str = "switch"
    images: list[PromptImage] = []


async def _upload_local(p: pathlib.Path) -> str:
    """Gambar lokal → Unggah tautan pendek ssupload dalam tiga langkah (hanya diperoleh di platform)."""
    _configure_vu()
    try:
        return await vu.upload_bytes(p.read_bytes(), _ctype_of(p))
    except RuntimeError as e:
        raise err(502, f"Gagal mengunggah gambar referensi: {str(e)[:160]}") from e


async def _prepare_uri(it: PromptImage, idx: int) -> str:
    """Ubah gambar referensi menjadi alamat yang diperoleh server.

 ⚠️ Insiden 17-10-2026: Pengguna menempelkan `"C:\\...\\fan.jpg"` dari "jalur salin" Explorer ke dalam kotak alamat.
 Kode lama **dirilis tanpa verifikasi** → Vidu mengembalikan prompt_operation_ack sukses=false dan layar tetap tidak berubah.
 Sekarang: tanda kutip secara otomatis dihilangkan; **Jalur absolut mesin lokal dibaca langsung dari disk dan diunggah ke tautan pendek**; alamat yang tidak dikenal akan selalu 400. Harap jelaskan format mana yang didukung."""
    raw = (it.image_uri or "").strip().strip('"').strip("'").strip()
    if not raw and (it.ref_name or "").strip():
        p = REFS_DIR / pathlib.Path(it.ref_name.strip()).name       # Mencegah penjelajahan direktori
        if not p.is_file():
            raise err(404, f"Tidak dalam referensi/ {it.ref_name}")
        return await _upload_local(p)
    if not raw:
        raise err(400, "Setiap gambar referensi harus memiliki image_uri atau ref_name")
    if raw.startswith("data:"):
        dec = _decode_data_url(raw)
        if not dec:
            raise err(400, f"Tidak. {idx + 1} Penguraian URL data gagal")
        data, ctype = dec
        _configure_vu()
        try:
            return await vu.upload_bytes(data, ctype)                # Konversikan ke tautan pendek: tidak dibatasi oleh WS 16MB
        except RuntimeError as e:
            raise err(502, f"Gagal mengunggah gambar referensi: {str(e)[:160]}") from e
    # Jalur file lokal (jalur absolut / UNC / file://) → baca unggahan disk
    if re.match(r"^[A-Za-z]:[\\/]", raw) or raw.startswith("\\\\") or raw.startswith("file://"):
        p = pathlib.Path(raw[len("file://"):] if raw.startswith("file://") else raw)
        if not p.is_absolute():
            p = REFS_DIR / p.name
        if not p.is_file():
            raise err(404, f"File ini tidak dapat ditemukan di mesin ini: {p}")
        return await _upload_local(p)
    if raw.startswith(("http://127.0.0.1", "http://localhost")):
        raise err(400, "Platform tidak dapat memperoleh alamat loopback lokal, silakan gunakan tautan pendek ssupload/URL data/alamat jaringan publik/jalur file lokal")
    if raw.startswith("ssupload:") or raw.startswith(("http://", "https://")):
        return raw
    raise err(400, "Alamat gambar referensi tidak didukung (didukung: jalur file lokal / nama file ref / tautan pendek ssupload / data:base64 / jaringan publik http(s))")


@app.get("/api/prompt")
async def prompt_state():
    """Status gambar referensi saat ini (menampilkan "apa yang telah digantung" di halaman)."""
    return {"ok": True, **engine.prompt_state()}


@app.post("/api/prompt")
async def prompt_op(body: PromptBody):
    """Ganti/hapus gambar referensi dalam sesi (tipe=11): ganti pakaian/ambil produk tertentu/ganti latar belakang."""
    op = (body.op_type or "switch").strip().lower()
    if op == "remove":
        try:
            return await engine.prompt_op([], "remove")
        except RuntimeError as e:
            raise err(409, str(e)) from e
    if op != "switch":
        raise err(400, "op_type hanya mendukung peralihan/penghapusan")
    if not body.images:
        raise err(400, "saklar memerlukan setidaknya 1 gambar referensi")
    if len(body.images) > 3:
        raise err(400, "Maksimum 3 gambar referensi sekaligus")
    used: set[str] = set()
    images: list[dict] = []
    now = int(time.time())
    for i, it in enumerate(body.images):
        uri = await _prepare_uri(it, i)
        iid = (it.image_id or "").strip() or f"ref-{now}-{i + 1}"
        if iid in used:
            raise err(400, f"image_id tidak dapat diulang dalam satu waktu: {iid}")
        used.add(iid)
        item: dict = {"image_uri": uri, "image_id": iid[:128]}
        if (it.kind or "").strip():
            item["kind"] = it.kind.strip().lower()
        if (it.user_text or "").strip():
            item["user_text"] = it.user_text.strip()[:200]
        images.append(item)
    try:
        return await engine.prompt_op(images, "switch")
    except RuntimeError as e:
        raise err(502, str(e)) from e


@app.get("/api/refs")
async def refs_list():
    """Gambar referensi tersedia di direktori refs/ (gambar produk/gambar pakaian/gambar latar belakang ditempatkan di sini, /api/prompt direferensikan dengan ref_name)."""
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for p in sorted(REFS_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            items.append({"name": p.name, "size": p.stat().st_size})
    return {"ok": True, "dir": str(REFS_DIR), "items": items}


@app.get("/api/avatars")
async def avatars_list():
    """Daftar aset akun + mana yang saat ini dikonfigurasi."""
    conf = appconf.load()
    cur = conf.get("avatar") or {}
    vidu = conf.get("vidu") or {}
    if not str(vidu.get("api_key") or "").strip() or "isi kunci" in str(vidu.get("api_key") or ""):
        return {"items": [], "current_avatar_id": str(cur.get("avatar_id") or ""),
                "current_image_uri": cur.get("image_uri") or "",
                "note": "Isi vidu.api_key di Pengaturan untuk memuat aset Vidu."}
    _configure_vu()
    try:
        out, page = [], 0
        while page <= 4:
            d = await vu.list_avatars(page, 100)
            items = d.get("items") or d.get("avatars") or []
            out += [_avatar_item(it) for it in items]
            if len(items) < 100:
                break
            page += 1
    except RuntimeError as e:
        raise err(502, f"Gagal menarik aset: {str(e)[:200]}") from e
    return {"items": out,
            "current_avatar_id": str(cur.get("avatar_id") or ""),
            "current_image_uri": cur.get("image_uri") or ""}


@app.post("/api/avatars/upload")
async def avatars_upload(file: UploadFile):
    """Unggah gambar → Unggah dalam tiga langkah ssupload tautan pendek → Daftarkan sebagai aset gambar di platform."""
    data = await file.read()
    if not data:
        raise err(400, "berkas kosong")
    if len(data) > 20 * 1024 * 1024:
        raise err(400, "Gambar melebihi 20 MB")
    ctype = file.content_type or "image/png"
    if not ctype.startswith("image/"):
        raise err(400, f"Hanya gambar, diterima {ctype}")
    _configure_vu()
    try:
        uri = await vu.upload_bytes(data, ctype)
        name = _clean_upload_name(file.filename or "").rsplit(".", 1)[0][:20] or "gambar saya"
        created = await vu.create_avatar(uri, name)
    except RuntimeError as e:
        raise err(502, f"Pembuatan gambar gagal: {str(e)[:200]}") from e
    item = created.get("avatar") or created.get("item") or created
    return {"ok": True, "id": str(item.get("id") or item.get("avatar_id") or ""),
            "name": item.get("name") or name, "uri": uri}


class AvatarUseBody(BaseModel):
    avatar_id: str = ""
    image_uri: str = ""


@app.post("/api/avatars/use")
async def avatars_use(body: AvatarUseBody):
    """Aktifkan aset (avatar_id) atau gambar sementara (image_uri); keduanya saling eksklusif, mesin image_uri diutamakan sehingga yang lain harus dihapus."""
    if not body.avatar_id and not body.image_uri:
        raise err(400, "avatar_id / image_uri setidaknya satu")
    patch: dict = {"avatar": {}}
    if body.avatar_id:
        patch["avatar"] = {"avatar_id": body.avatar_id.strip(), "image_uri": None}
    else:
        patch["avatar"] = {"avatar_id": None, "image_uri": body.image_uri.strip()}
    appconf.patch(patch)
    return {"ok": True, "avatar": appconf.load().get("avatar")}


class AvatarDeleteBody(BaseModel):
    avatar_id: str


@app.post("/api/avatars/delete")
async def avatars_delete(body: AvatarDeleteBody):
    _configure_vu()
    try:
        await vu.delete_avatar(body.avatar_id.strip())
    except RuntimeError as e:
        raise err(502, f"Penghapusan gagal: {str(e)[:200]}") from e
    return await avatars_list()


# ────────────??

def _key_name(key: str) -> str:
    return key[-8:] if len(key) > 8 else key


def _vidu_keys() -> list[str]:
    vidu = appconf.load().get("vidu") or {}
    keys = [k for k in (vidu.get("api_keys") or []) if isinstance(k, str) and k]
    active = vidu.get("api_key") or ""
    if active and active not in keys:
        keys.insert(0, active)               # Kunci yang valid saat ini selalu ada dalam daftar
    return keys


def _keys_view() -> dict:
    active = (appconf.load().get("vidu") or {}).get("api_key") or ""
    masked = (active[:6] + "…" + active[-4:]) if len(active) > 12 else active
    return {"active": _key_name(active), "active_masked": masked,
            "keys": [_key_name(k) for k in _vidu_keys()]}


@app.get("/api/vidu/keys")
async def vidu_keys_get():
    """Saat pertama kali Anda berkunjung, kunci saat ini akan dimasukkan ke dalam daftar cadangan (Anda dapat mengalihkannya kembali nanti)."""
    vidu = appconf.load().get("vidu") or {}
    active = vidu.get("api_key") or ""
    stored = vidu.get("api_keys") or []
    if active and active not in stored:
        appconf.patch({"vidu": {"api_keys": [active] + [k for k in stored if k]}})
    return _keys_view()


class ViduKeyBody(BaseModel):
    action: str                      # add | activate | delete
    key: str = ""
    name: str = ""                   # kunci 8 digit terakhir
    activate: bool = True            # Apakah akan segera mengaktifkannya saat menambahkan


@app.post("/api/vidu/keys")
async def vidu_keys_post(body: ViduKeyBody):
    if body.action == "add":
        key = body.key.strip()
        if not key.startswith("vda_") or len(key) < 16:
            raise err(400, "Format kunci salah: harus dimulai dengan vda_")
        keys = _vidu_keys()
        if key not in keys:
            keys.append(key)
        updates: dict = {"vidu": {"api_keys": keys}}
        if body.activate:
            updates["vidu"]["api_key"] = key
        appconf.patch(updates)
        return {"ok": True, **_keys_view()}
    if body.action == "activate":
        target = next((k for k in _vidu_keys() if _key_name(k) == body.name), "")
        if not target:
            raise err(404, "Kunci ini tidak ada dalam daftar cadangan")
        appconf.patch({"vidu": {"api_key": target}})
        return {"ok": True, **_keys_view()}
    if body.action == "delete":
        active = (appconf.load().get("vidu") or {}).get("api_key") or ""
        if body.name == _key_name(active):
            raise err(400, "Kunci yang aktif saat ini tidak dapat dihapus. Beralih ke kunci lain terlebih dahulu.")
        appconf.patch({"vidu": {"api_keys": [k for k in _vidu_keys()
                                             if _key_name(k) != body.name]}})
        return {"ok": True, **_keys_view()}
    raise err(400, f"Tindakan tidak diketahui: {body.action}")


# ────────────────────────── Lainnya ────────────────────────────

@app.get("/api/credits")
async def credits():
    _configure_vu()
    try:
        return await vu.credits()
    except RuntimeError as e:
        raise err(502, str(e)) from e


@app.exception_handler(Exception)
async def unhandled(request, exc):  # pragma: no cover
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})
