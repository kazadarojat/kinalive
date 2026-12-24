r"""Kinalive - Live Realtime (voice changer langsung + face tracking/filter).

Jalur langsung tanpa perantara:
  Mic    -> VoiceLive (RVC / VCClient, chunk 80 ms) -> CABLE Input / speaker
  Kamera -> FaceLive (Deep-Live-Cam, tracking tiap 33 ms + swap) -> OBS -> TikTok

Perintah:
  python tools\kinalive_realtime.py start
  python tools\kinalive_realtime.py status
  python tools\kinalive_realtime.py stop [--all]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VC_DIR = ROOT / "voicelive" / "vcclient-3.0.2-windows-x86_64"
VC_SERVER = VC_DIR / "vcclient-server.exe"
VC_PORT = 18888
VC_BASE = f"http://127.0.0.1:{VC_PORT}/api/v1"

FACE_DIR = ROOT / "facelive"
FACE_PY = FACE_DIR / "venv" / "Scripts" / "python.exe"
FACE_RUN = FACE_DIR / "run.py"
FACE_FACE = ROOT / "assets" / "local" / "face" / "kina_face.png"

OBS_EXE = Path(r"C:\Program Files\obs-studio\bin\64bit\obs64.exe")
FFMPEG_BIN = Path(r"C:\ffmpeg\bin")

LOG_DIR = ROOT / "logs"
STATE_FILE = ROOT / ".cache" / "realtime-state.json"
VC_LOG = LOG_DIR / "vcclient-realtime.log"

DEFAULT_SAMPLE = "tsukuyomi"
FACE_TRACK_MS = "33"
FACE_CAPTURE_SIZE = [640, 480]
VOICE_CHUNK_FAST = 0.06
VOICE_CHUNK_SAFE = 0.08
VOICE_CROSSFADE = 0.01
VOICE_SOLA = 0.01
VOICE_PITCH_DEFAULT = 0.0
VOICE_INDEX_DEFAULT = 0.0
VOICE_PROTECT_DEFAULT = 0.5
VOICE_CONTEXT_DEFAULT = 0.4
VOICE_GAIN_DEFAULT = 0.0
VOICE_PRECISION_DEFAULT = "default"
VOICE_F0_MODE_DEFAULT = "rolling"
CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200
LOG_MAX_BYTES = 2_000_000


def log(msg: str = "") -> None:
    print(msg, flush=True)


def open_log(path: Path):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        if path.exists() and path.stat().st_size > LOG_MAX_BYTES:
            path.replace(path.with_name(path.name + ".old"))
    except OSError:
        pass
    return open(path, "ab")


def estimate_total_ms(status: dict) -> float:
    """Perkiraan latensi total setara tampilan VoiceLive (chunk + proses + crossfade + perangkat)."""
    eng = status.get("engine") or {}
    perf = status.get("perf") or {}
    total = (
        float(eng.get("chunk_sec") or 0) * 1000
        + float(perf.get("proc_ms_p50") or 0)
        + float(eng.get("latency_sec") or 0) * 1000
        + float(perf.get("input_queue_ms") or 0)
        + float(perf.get("output_queue_ms") or 0)
        + float(perf.get("device_in_delay_ms") or 0)
        + float(perf.get("device_out_delay_ms") or 0)
    )
    return total


def http_json(method: str, path: str, body=None, timeout: float = 30.0, raw: bytes | None = None):
    url = VC_BASE + path
    headers = {"Accept": "application/json"}
    data = raw
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            try:
                return json.loads(text) if text else {}
            except json.JSONDecodeError:
                return {"_text": text}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        try:
            err = json.loads(detail).get("error") or {}
            msg = err.get("message") or detail
        except Exception:
            msg = detail
        raise RuntimeError(f"HTTP {exc.code} {method} {path}: {msg}") from exc


def server_up() -> bool:
    try:
        info = http_json("GET", "/info", timeout=1.5)
        return info.get("api") == "v1"
    except Exception:
        return False


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def ensure_server() -> int | None:
    """Start vcclient-server headless (detached) if it isn't running. Returns new PID or None."""
    if server_up():
        log(f"[VoiceLive] server sudah jalan di http://127.0.0.1:{VC_PORT}")
        return None
    if not VC_SERVER.exists():
        raise RuntimeError(f"vcclient-server.exe tidak ditemukan: {VC_SERVER}")
    log_handle = open_log(VC_LOG)
    cmd = [str(VC_SERVER), "--port", str(VC_PORT), "--no-log-file"]
    proc = subprocess.Popen(
        cmd,
        cwd=str(VC_DIR),
        stdin=subprocess.DEVNULL,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        creationflags=CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP,
    )
    log_handle.close()
    deadline = time.time() + 20
    while time.time() < deadline:
        if server_up():
            log(f"[VoiceLive] server siap di http://127.0.0.1:{VC_PORT}")
            return proc.pid
        time.sleep(0.4)
    raise RuntimeError(f"Server VCClient tidak merespons di port {VC_PORT}. Cek {VC_LOG}")


def sample_progress(sample_id: str) -> dict:
    data = http_json("GET", "/samples")
    for s in data.get("samples", []):
        if s.get("id") == sample_id:
            return s
    raise RuntimeError(f"Sample model '{sample_id}' tidak ada. Pilihan: "
                       + ", ".join(x.get("id", "?") for x in data.get("samples", [])))


def ensure_model(args) -> str:
    models = http_json("GET", "/models")
    current = [m for m in models.get("models", [])]

    if args.import_model:
        path = Path(args.import_model)
        if not path.is_file():
            raise RuntimeError(f"File model tidak ada: {path}")
        log(f"[VoiceLive] mengunggah model {path.name} ...")
        raw = path.read_bytes()
        res = http_json("POST", f"/models/upload?name={urllib.parse.quote(path.stem)}", raw=raw, timeout=120)
        model = res.get("model") or {}
        if model.get("id"):
            chosen = select_model(model["id"])
            index_path = companion_index(path)
            if index_path is not None:
                upload_index_file(chosen, index_path)
            return chosen
        current = http_json("GET", "/models").get("models", [])

    if args.model:
        if args.model in [m.get("id") for m in current]:
            return select_model(args.model)
        raise RuntimeError(f"Model '{args.model}' tidak terpasang. Terpasang: {[m.get('id') for m in current]}")

    if current:
        selected = models.get("selected")
        chosen = selected or current[0].get("id")
        return select_model(chosen)

    # Belum ada model: coba model lokal di assets/local/voice, lalu model contoh.
    local_dir = ROOT / "assets" / "local" / "voice"
    local_pth = sorted(local_dir.glob("*.pth")) if local_dir.is_dir() else []
    if local_pth:
        log(f"[VoiceLive] mengunggah model lokal {local_pth[0].name} ...")
        raw = local_pth[0].read_bytes()
        res = http_json("POST", f"/models/upload?name={urllib.parse.quote(local_pth[0].stem)}", raw=raw, timeout=180)
        model_id = (res.get("model") or {}).get("id")
        if not model_id:
            raise RuntimeError("Upload model lokal gagal.")
        chosen = select_model(model_id)
        index_path = companion_index(local_pth[0])
        if index_path is not None:
            upload_index_file(chosen, index_path)
        return chosen

    sid = args.sample
    info = sample_progress(sid)
    if info.get("progress", {}).get("state") != "installed":
        total = info.get("bytes") or 0
        log(f"[VoiceLive] belum ada model suara. Mengunduh contoh '{info.get('name', sid)}' "
            f"({total / 1e6:.1f} MB) sekali saja ...")
        http_json("POST", f"/samples/{sid}/download", timeout=30)
        last_line = 0
        deadline = time.time() + 1800
        while time.time() < deadline:
            st = sample_progress(sid)
            prog = st.get("progress", {})
            if prog.get("state") == "error":
                raise RuntimeError(f"Gagal mengunduh model contoh: {prog.get('error')}")
            if st.get("state") == "installed" or prog.get("state") == "installed":
                break
            done = prog.get("bytes") or 0
            if total and time.time() - last_line > 2:
                print(f"\r[VoiceLive] mengunduh model: {done / 1e6:.1f}/{total / 1e6:.1f} MB "
                      f"({done * 100 / total:.0f}%)", end="", flush=True)
                last_line = time.time()
            time.sleep(1.0)
        print()
    models = http_json("GET", "/models")
    current = models.get("models", [])
    if not current:
        raise RuntimeError("Model contoh sudah terunduh tetapi tidak muncul di daftar model.")
    return select_model(models.get("selected") or current[0].get("id"))


def select_model(model_id: str) -> str:
    res = http_json("POST", f"/models/{model_id}/select?wait_ms=3000", {})
    log(f"[VoiceLive] model aktif: {model_id}")
    return model_id


def upload_index_file(model_id: str, index_path: str | Path) -> dict:
    """Unggah file .index (Faiss) untuk model RVC yang sudah terpasang."""
    path = Path(index_path)
    if not path.is_file():
        raise RuntimeError(f"File index tidak ada: {index_path}")
    res = http_json(
        "PUT",
        f"/models/{urllib.parse.quote(model_id)}/index",
        raw=path.read_bytes(),
        timeout=180,
    )
    log(f"[VoiceLive] index terpasang untuk {model_id}: {path.name}")
    return res


def companion_index(pth_path: str | Path) -> Path | None:
    path = Path(pth_path)
    for suffix in (".index", ".INDEX"):
        candidate = path.with_suffix(suffix)
        if candidate.is_file():
            return candidate
    return None


def pick_device(devices: list[dict], direction: str, wanted: str | None, prefer_cable: bool):
    key = "input" if direction == "input" else "output"
    default_key = "default_input" if direction == "input" else "default_output"
    pool = [d for d in devices if d.get(key)]
    if wanted:
        w = wanted.lower()
        for d in pool:
            if w in (d.get("name") or "").lower():
                return d
        log(f"[VoiceLive] peringatan: perangkat {direction} '{wanted}' tidak ada, pakai default.")
    if prefer_cable:
        for d in pool:
            if "cable input" in (d.get("name") or "").lower():
                return d
    for d in pool:
        if d.get(default_key):
            return d
    return pool[0] if pool else None


def voice_status_unstable(status: dict) -> bool:
    """Status /status mentah dari VCClient menunjukkan CPU tidak sanggup mengejar chunk."""
    perf = status.get("perf") or {}
    eng = status.get("engine") or {}
    if int(perf.get("deadline_misses") or 0) > 0:
        return True
    if float(perf.get("input_dropped_ms") or 0.0) > 0.0:
        return True
    chunk_ms = float(eng.get("chunk_sec") or 0.0) * 1000.0
    if chunk_ms <= 0.0:
        return False
    proc50 = float(perf.get("proc_ms_p50") or 0.0)
    proc99 = float(perf.get("proc_ms_p99") or 0.0)
    return (proc50 > 0.84 * chunk_ms
            or (proc99 > 0.0 and proc99 > 0.96 * chunk_ms))


def _clamp(value, low: float, high: float, default: float = 0.0) -> float:
    try:
        return float(min(high, max(low, float(value))))
    except (TypeError, ValueError):
        return float(default)


def voice_targets(args) -> dict:
    """Nilai tuning suara yang deterministik (menggantikan setelan UI VCClient yang basi)."""
    precision = str(getattr(args, "voice_precision", VOICE_PRECISION_DEFAULT) or VOICE_PRECISION_DEFAULT)
    if precision not in ("default", "fp32", "fp16"):
        precision = VOICE_PRECISION_DEFAULT
    f0_mode = str(getattr(args, "voice_f0_mode", VOICE_F0_MODE_DEFAULT) or VOICE_F0_MODE_DEFAULT)
    if f0_mode not in ("rolling", "full"):
        f0_mode = VOICE_F0_MODE_DEFAULT
    return {
        "pitch_shift": round(_clamp(getattr(args, "voice_pitch", VOICE_PITCH_DEFAULT), -48.0, 48.0), 2),
        "index_ratio": round(_clamp(getattr(args, "voice_index", VOICE_INDEX_DEFAULT), 0.0, 1.0), 3),
        "protect": round(_clamp(getattr(args, "voice_protect", VOICE_PROTECT_DEFAULT), 0.0, 0.5), 3),
        "context_sec": round(_clamp(getattr(args, "voice_context", VOICE_CONTEXT_DEFAULT), 0.0, 10.0), 2),
        "input_gain_db": round(_clamp(getattr(args, "voice_in_gain", VOICE_GAIN_DEFAULT), -60.0, 24.0), 1),
        "output_gain_db": round(_clamp(getattr(args, "voice_out_gain", VOICE_GAIN_DEFAULT), -60.0, 24.0), 1),
        "precision": precision,
        "f0_mode": f0_mode,
    }


def _differs(current, target, tol: float) -> bool:
    try:
        return abs(float(current) - float(target)) > tol
    except (TypeError, ValueError):
        return True


def apply_voice_tuning(args) -> float:
    settings = http_json("GET", "/settings").get("settings", {})
    g = settings.get("global") or {}
    m = settings.get("model") or {}
    chunk_target = round(float(args.voice_chunk), 2)
    if args.no_tune:
        log("[VoiceLive] tuning latensi dilewati (--no-tune); memakai setelan UI saat ini")
        return round(float(m.get("chunk_sec") or chunk_target), 2)

    targets = voice_targets(args)
    threads = args.voice_threads or min(8, max(4, (os.cpu_count() or 4) // 2))
    gpatch = {}
    if _differs(g.get("threads"), threads, 0.0):
        gpatch["threads"] = int(threads)
    if _differs(g.get("crossfade_sec"), VOICE_CROSSFADE, 1e-4):
        gpatch["crossfade_sec"] = VOICE_CROSSFADE
    if _differs(g.get("sola_sec"), VOICE_SOLA, 1e-4):
        gpatch["sola_sec"] = VOICE_SOLA
    if str(g.get("precision") or "") != targets["precision"]:
        gpatch["precision"] = targets["precision"]
    if str(g.get("f0_mode") or "") != targets["f0_mode"]:
        gpatch["f0_mode"] = targets["f0_mode"]
    for key in ("input_gain_db", "output_gain_db"):
        if _differs(g.get(key), targets[key], 1e-3):
            gpatch[key] = targets[key]

    mpatch = {}
    if _differs(m.get("chunk_sec"), chunk_target, 1e-4):
        mpatch["chunk_sec"] = chunk_target
    for key in ("pitch_shift", "index_ratio", "protect", "context_sec"):
        if _differs(m.get(key), targets[key], 1e-4):
            mpatch[key] = targets[key]

    # Field global dan model tidak boleh dicampur dalam satu PATCH (server menolak HTTP 400).
    if gpatch:
        http_json("PATCH", "/settings?wait_ms=8000", {"global": gpatch})
    if mpatch:
        http_json("PATCH", "/settings?wait_ms=8000", {"model": mpatch})
    if gpatch or mpatch:
        log(f"[VoiceLive] tuning suara: chunk {chunk_target * 1000:.0f} ms, "
            f"threads {threads}, pitch {targets['pitch_shift']:+.1f} st, "
            f"index {targets['index_ratio'] * 100:.0f}%, "
            f"proteksi {targets['protect']:.2f}, konteks {targets['context_sec'] * 1000:.0f} ms, "
            f"gain {targets['input_gain_db']:+.0f}/{targets['output_gain_db']:+.0f} dB")
    return chunk_target


def ensure_voice(args) -> dict:
    server_pid = ensure_server()
    model_id = ensure_model(args)

    status = http_json("GET", "/status")
    if status.get("state") == "loading":
        wait_until = time.time() + 60.0
        while status.get("state") == "loading" and time.time() < wait_until:
            time.sleep(0.25)
            status = http_json("GET", "/status")

    settings = http_json("GET", "/settings").get("settings", {})
    g_settings = settings.get("global") or {}
    m_settings = settings.get("model") or {}
    current_backend = g_settings.get("backend")
    wanted_backend = args.backend or current_backend or "cpu"
    target_chunk = round(float(
        m_settings.get("chunk_sec") or args.voice_chunk
        if args.no_tune else args.voice_chunk
    ), 2)
    target_threads = args.voice_threads or min(8, max(4, (os.cpu_count() or 4) // 2))
    targets = voice_targets(args)

    state = status.get("state")
    pre_error = str(status.get("last_error") or "")
    if (wanted_backend == "directml" and state == "error"
            and ("out of memory" in pre_error.lower() or "oom" in pre_error.lower())):
        log(f"[VoiceLive] DirectML sebelumnya gagal ({pre_error}); memakai CPU.")
        wanted_backend = "cpu"

    devices = http_json("GET", "/audio/devices").get("devices", [])
    mic = pick_device(devices, "input", args.mic, prefer_cable=False)
    out = pick_device(devices, "output", args.out, prefer_cable=True)
    if not mic or not out:
        raise RuntimeError("Perangkat audio input/output tidak ditemukan.")

    def _route_payload() -> dict:
        return {
            "input": "mic",
            "output": "speaker",
            "input_device": mic["id"],
            "output_device": out["id"],
        }

    def _summary(st: dict, final_chunk: float, tuning: dict | None = None) -> dict:
        engine = st.get("engine") or {}
        perf = st.get("perf") or {}
        actual = engine.get("backend") or wanted_backend
        latency_ms = float(engine.get("latency_sec") or 0) * 1000
        proc_ms = float(perf.get("proc_ms_p50") or 0)
        total_ms = estimate_total_ms(st)
        log(f"[VoiceLive] SIAP - suara langsung diubah, "
            f"latensi total ~{total_ms:.0f} ms (proses {proc_ms:.0f} ms/chunk {final_chunk * 1000:.0f} ms)")
        cable = "cable input" in (out.get("name") or "").lower()
        if not cable:
            log("  Catatan: VB-Audio Cable belum terpasang; output ke speaker.")
            log("  Untuk live di Kinalive, pasang VB-Cable agar audio bisa diambil dari CABLE Output.")
        else:
            log("  Output ke CABLE Input; di tab Live Kinalive pilih perangkat audio CABLE Output.")
        result = {"model": model_id, "backend": actual, "mic": mic["name"],
                  "out": out["name"], "cable": cable, "server_pid": server_pid,
                  "chunk_sec": final_chunk, "engine_ms": latency_ms, "total_ms": total_ms}
        if tuning:
            result.update(tuning)
        return result

    engine = status.get("engine") or {}
    actual_backend = engine.get("backend") or current_backend
    if state == "running":
        cur_chunk = float(engine.get("chunk_sec") or m_settings.get("chunk_sec") or 0.0)
        cur_threads = int(g_settings.get("threads") or 0)
        tuning_same = all(
            not _differs(m_settings.get(key), targets[key], tol)
            for key, tol in (("pitch_shift", 1e-3), ("index_ratio", 1e-4),
                             ("protect", 1e-4), ("context_sec", 1e-4))
        )
        global_same = all(
            not _differs(g_settings.get(key), targets[key], 1e-3)
            for key in ("input_gain_db", "output_gain_db")
        ) and str(g_settings.get("precision") or "") == targets["precision"] \
          and str(g_settings.get("f0_mode") or "") == targets["f0_mode"]
        same_config = (
            actual_backend == wanted_backend
            and (args.no_tune or (
                abs(cur_chunk - target_chunk) <= 1e-4 and cur_threads == target_threads
                and tuning_same and global_same))
        )
        if same_config:
            log("[VoiceLive] konversi sudah berjalan dengan setelan yang sama; tidak diubah.")
            route = status.get("route") or {}
            if (str(route.get("input_device")) != str(mic.get("id"))
                    or str(route.get("output_device")) != str(out.get("id"))):
                http_json("PUT", "/route?wait_ms=5000", _route_payload())
                log(f"[VoiceLive] rute langsung: {mic['name']}  ->  {out['name']}")
            current_tuning = {key: m_settings.get(key) for key in
                              ("pitch_shift", "index_ratio", "protect", "context_sec")}
            current_tuning.update({key: g_settings.get(key) for key in
                                   ("input_gain_db", "output_gain_db")})
            return _summary(status, round(cur_chunk or target_chunk, 2), current_tuning)
        log("[VoiceLive] konversi berjalan dengan setelan berbeda; "
            "mulai ulang agar perubahan berlaku tanpa PATCH saat live.")
        try:
            http_json("POST", "/stop?wait_ms=3000", {}, timeout=10)
        except Exception as exc:
            log(f"[VoiceLive] peringatan stop konversi lama: {exc}")
        wait_until = time.time() + 6.0
        while time.time() < wait_until:
            time.sleep(0.25)
            status = http_json("GET", "/status")
            if status.get("state") not in ("running", "loading"):
                break
        state = status.get("state")

    if current_backend != wanted_backend:
        http_json("PATCH", "/settings?wait_ms=3000", {"global": {"backend": wanted_backend}})
        current_backend = wanted_backend
    log(f"[VoiceLive] backend: {wanted_backend}")

    chunk = apply_voice_tuning(args)
    active_tuning = dict(targets) if not args.no_tune else {}

    http_json("PUT", "/route?wait_ms=5000", _route_payload())
    log(f"[VoiceLive] rute langsung: {mic['name']}  ->  {out['name']}")

    status = http_json("GET", "/status")

    def _start_with_backend(backend: str) -> tuple[dict | None, Exception | None]:
        nonlocal current_backend
        if current_backend != backend:
            http_json("PATCH", "/settings?wait_ms=3000", {"global": {"backend": backend}})
            current_backend = backend
        try:
            http_json("POST", "/start?wait_ms=15000", {})
        except Exception as exc:
            return None, exc
        t0 = time.time()
        st = http_json("GET", "/status")
        while st.get("state") == "loading" and time.time() - t0 < 60:
            time.sleep(0.25)
            st = http_json("GET", "/status")
        return st, None

    def _wait_stopped() -> dict:
        wait_until = time.time() + 6.0
        st = status
        while time.time() < wait_until:
            time.sleep(0.25)
            st = http_json("GET", "/status")
            if st.get("state") not in ("running", "loading"):
                break
        return st

    if status.get("state") != "running":
        status, err = _start_with_backend(wanted_backend)
        if err is not None or status is None or status.get("state") != "running":
            reason = err if err is not None else f"state={status.get('state')} error={status.get('last_error')}"
            if wanted_backend == "directml":
                log(f"[VoiceLive] DirectML gagal ({reason}); fallback ke CPU.")
                wanted_backend = "cpu"
                status, err = _start_with_backend("cpu")
            if err is not None:
                raise err
            if status is None or status.get("state") != "running":
                raise RuntimeError(f"VoiceLive gagal mulai: state={status.get('state') if status else None} "
                                   f"error={status.get('last_error') if status else err}")
        if not args.no_tune and chunk < VOICE_CHUNK_SAFE - 1e-4:
            time.sleep(2.5)
            check = http_json("GET", "/status")
            if check.get("state") == "running" and voice_status_unstable(check):
                log(f"[VoiceLive] CPU belum stabil pada chunk {chunk * 1000:.0f} ms; "
                    f"mulai ulang sekali dengan chunk {VOICE_CHUNK_SAFE * 1000:.0f} ms agar suara mulus.")
                try:
                    http_json("POST", "/stop?wait_ms=3000", {}, timeout=10)
                except Exception as exc:
                    log(f"[VoiceLive] peringatan stop saat stabilisasi: {exc}")
                status = _wait_stopped()
                http_json("PATCH", "/settings?wait_ms=8000",
                          {"model": {"chunk_sec": VOICE_CHUNK_SAFE}})
                chunk = VOICE_CHUNK_SAFE
                status, err = _start_with_backend(wanted_backend)
                if err is not None or status is None or status.get("state") != "running":
                    reason = err if err is not None else f"state={status.get('state') if status else None} " \
                                                         f"error={status.get('last_error') if status else '?'}"
                    raise RuntimeError(f"VoiceLive gagal mulai ulang pada chunk 80 ms: {reason}")

    actual_chunk = float((status.get("engine") or {}).get("chunk_sec") or chunk)
    return _summary(status, round(actual_chunk, 2), active_tuning)


def write_face_settings(args) -> None:
    """Set switch_states.json FaceLive: tracking + filter realtime (async swap, mirror, FPS)."""
    state_path = FACE_DIR / "switch_states.json"
    state = {}
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        state = {}
    state.update({
        "live_mirror": True,
        "live_resizable": True,
        "live_async_swap": True,
        "show_fps": True,
        "color_correction": True,
        "poisson_blend": False,
        "many_faces": False,
        "map_faces": False,
        "fp_ui": {"face_enhancer": False, "face_enhancer_gpen256": False, "face_enhancer_gpen512": False},
        "mouth_mask": False,
        "show_mouth_mask_box": False,
        "mouth_mask_size": 0.0,
        "det_size": int(args.face_det),
        "nsfw_filter": False,
        "capture_resolution": list(FACE_CAPTURE_SIZE),
    })
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def ensure_face(args, state: dict) -> int | None:
    pid = state.get("face_pid")
    if pid_alive(pid):
        log(f"[FaceLive] sudah jalan (PID {pid})")
        return pid
    if not FACE_PY.exists():
        log(f"[FaceLive] tidak ditemukan: {FACE_PY}")
        return None
    if not FACE_RUN.exists():
        log(f"[FaceLive] tidak ditemukan: {FACE_RUN}")
        return None
    write_face_settings(args)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PATH"] = f"{FFMPEG_BIN};{FACE_DIR};" + env.get("PATH", "")
    env.setdefault("KINALIVE_FACE_TRACK_MS", FACE_TRACK_MS)
    cmd = [
        str(FACE_PY), "run.py",
        "--execution-provider", "dml",
        "--lang", "id",
        "--live-resizable",
        "--live-mirror",
        "--det-size", str(args.face_det),
    ]
    face_log = LOG_DIR / "facelive-realtime.log"
    log_handle = open_log(face_log)
    proc = subprocess.Popen(
        cmd,
        cwd=str(FACE_DIR),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        creationflags=CREATE_NEW_PROCESS_GROUP,
    )
    log_handle.close()
    log(f"[FaceLive] dibuka (PID {proc.pid}) - tracking tiap {env['KINALIVE_FACE_TRACK_MS']} ms + "
        f"swap async, mirror, FPS, det {args.face_det}, capture {FACE_CAPTURE_SIZE[0]}x{FACE_CAPTURE_SIZE[1]}")
    log(f"  Log: {face_log}")
    if FACE_FACE.exists():
        log(f"  Wajah referensi: {FACE_FACE}")
        log("  Pilih wajah referensi + kamera, lalu klik 'Langsung' (Live). Jendela 'Live Preview' = output.")
    return proc.pid


def ensure_obs(state: dict) -> int | None:
    pid = state.get("obs_pid")
    if pid_alive(pid):
        log(f"[OBS] sudah jalan (PID {pid})")
        return pid
    if not OBS_EXE.exists():
        log(f"[OBS] tidak ditemukan di {OBS_EXE}")
        return None
    proc = subprocess.Popen(
        [str(OBS_EXE)],
        cwd=str(OBS_EXE.parent),
        creationflags=CREATE_NEW_PROCESS_GROUP,
    )
    log(f"[OBS] dibuka (PID {proc.pid})")
    return proc.pid


def cmd_start(args) -> int:
    state = load_state()
    if not args.no_voice:
        try:
            state["voice"] = ensure_voice(args)
            if (state["voice"] or {}).get("server_pid"):
                state["vc_pid"] = state["voice"]["server_pid"]
        except Exception as exc:
            log(f"[VoiceLive] GAGAL: {exc}")
            if args.voice_only:
                return 1
    if not args.no_face:
        state["face_pid"] = ensure_face(args, state)
    if not args.no_obs:
        state["obs_pid"] = ensure_obs(state)
    save_state(state)
    if args.open_ui and not args.no_voice:
        webbrowser.open(f"http://127.0.0.1:{VC_PORT}/")
    log()
    log("== Live Realtime siap (tracking wajah + ubah suara) ==")
    log("  Suara : Mic -> VoiceLive (RVC) -> CABLE Input / speaker")
    log("  Wajah : Kamera -> FaceLive (tracking + filter) -> Live Preview -> OBS")
    if not args.no_voice:
        v = state.get("voice") or {}
        log(f"  Suara : {v.get('mic', '?')} -> {v.get('model', '?')} -> {v.get('out', '?')} "
            f"[{v.get('backend', '?')}]  ~{v.get('total_ms', 0):.0f} ms")
    if not args.no_face and state.get("face_pid"):
        log("  Wajah : pilih wajah + kamera di FaceLive, klik 'Langsung'; cek FPS di Live Preview.")
    if not args.no_obs and state.get("obs_pid"):
        log("  OBS   : Window Capture = 'Live Preview'; Audio = CABLE Output / Desktop Audio.")
    log("  Cek   : python tools\\kinalive_realtime.py status")
    log("  Stop  : Berhenti-LiveRealtime.cmd [--all]")
    return 0


def cmd_status(_args) -> int:
    print("== Kinalive Live Realtime ==")
    ok = server_up()
    if not ok:
        print("VoiceLive: server tidak berjalan di port", VC_PORT)
    else:
        st = http_json("GET", "/status")
        eng = st.get("engine") or {}
        perf = st.get("perf") or {}
        models = http_json("GET", "/models")
        print(f"VoiceLive: state={st.get('state')}  model={models.get('selected')}  "
              f"backend={(eng.get('backend') if eng else None)}")
        if eng:
            total = estimate_total_ms(st)
            print(f"  latensi total ~{total:.0f} ms (chunk {float(eng.get('chunk_sec') or 0) * 1000:.0f} ms, "
                  f"proses p50={perf.get('proc_ms_p50', 0):.1f} ms, p99={perf.get('proc_ms_p99', 0):.1f} ms)")
            misses = int(perf.get("deadline_misses") or 0)
            dropped = float(perf.get("input_dropped_ms") or 0)
            if misses or dropped:
                print(f"  peringatan: overrun={misses}, input_drop={dropped:.0f} ms "
                      f"(coba --voice-chunk 0.08 bila sering)")
            extra = f"device in={perf.get('device_in_delay_ms', 0):.0f} ms, out={perf.get('device_out_delay_ms', 0):.0f} ms"
            print(f"  antrean/tempo: in={perf.get('input_queue_ms', 0):.0f} ms, out={perf.get('output_queue_ms', 0):.0f} ms, {extra}")
        route = st.get("route") or {}
        print(f"  rute: {route.get('input')}={route.get('input_device')} -> {route.get('output')}={route.get('output_device')}")
        print(f"  level: in={st.get('input_level_db')} dB  out={st.get('output_level_db')} dB")
        if st.get("last_error"):
            print("  error:", st.get("last_error"))
    state = load_state()
    print(f"FaceLive: {'jalan' if pid_alive(state.get('face_pid')) else 'tidak jalan'} (PID {state.get('face_pid')})")
    print(f"OBS     : {'jalan' if pid_alive(state.get('obs_pid')) else 'tidak jalan'} (PID {state.get('obs_pid')})")
    return 0


def cmd_stop(args) -> int:
    if server_up():
        try:
            http_json("POST", "/stop?wait_ms=3000", {}, timeout=10)
            print("VoiceLive: konversi dihentikan (mic/audio dilepas).")
        except Exception as exc:
            print("VoiceLive: gagal stop:", exc)
    state = load_state()
    stopped_vc = False
    for key, label in (("face_pid", "FaceLive"), ("obs_pid", "OBS"), ("vc_pid", "Server VoiceLive")):
        pid = state.get(key)
        if pid and pid_alive(pid) and (key != "obs_pid" or args.all):
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"{label}: dihentikan (PID {pid}).")
            state[key] = None
            if key == "vc_pid":
                stopped_vc = True
    if server_up() or (os.name == "nt" and not stopped_vc):
        # Server headless yatim (mis. dimulai dari perintah models) tetap dibersihkan.
        subprocess.run(["taskkill", "/IM", "vcclient-server.exe", "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if server_up():
            print("Server VoiceLive: dimatikan paksa.")
    save_state(state)
    return 0


def cmd_models(_args) -> int:
    pid = ensure_server()
    try:
        models = http_json("GET", "/models")
        print("Terpasang:", [(m.get("id"), m.get("name")) for m in models.get("models", [])],
              "selected=", models.get("selected"))
        samples = http_json("GET", "/samples")
        print("Contoh:")
        for s in samples.get("samples", []):
            print(f"  {s.get('id'):16s} {s.get('name')}  {(s.get('bytes') or 0) / 1e6:.0f} MB  state={s.get('state')}")
    finally:
        if pid:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Kinalive Live Realtime (voice langsung + face tracking/filter)")
    sub = ap.add_subparsers(dest="cmd")

    p_start = sub.add_parser("start", help="jalankan VoiceLive + FaceLive + OBS")
    p_start.add_argument("--backend", choices=["cpu", "directml"], default=None,
                         help="backend RVC (default: cpu - realtime, tidak rebutan VRAM dengan FaceLive)")
    p_start.add_argument("--sample", default=DEFAULT_SAMPLE, help="id model contoh VCClient jika belum ada model")
    p_start.add_argument("--model", default=None, help="id model terpasang yang dipakai")
    p_start.add_argument("--import", dest="import_model", default=None, help="path file .pth untuk diunggah")
    p_start.add_argument("--mic", default=None, help="kata kunci nama mikrofon (default: default Windows)")
    p_start.add_argument("--out", default=None, help="kata kunci nama output (default: CABLE Input, lalu speaker)")
    p_start.add_argument("--face-det", type=int, choices=[160, 320, 640], default=320,
                         help="ukuran deteksi wajah FaceLive (320 = cepat)")
    p_start.add_argument("--voice-chunk", type=float, default=VOICE_CHUNK_SAFE,
                         help="panjang chunk RVC dalam detik (default 0.08 aman; 0.06 lebih cepat "
                              "tetapi hanya bila CPU longgar, otomatis naik ke 0.08 bila kewalahan)")
    p_start.add_argument("--voice-threads", type=int, default=0,
                         help="thread CPU untuk RVC (default 0 = otomatis, 8 di mesin ini)")
    p_start.add_argument("--voice-pitch", type=float, default=VOICE_PITCH_DEFAULT,
                         help="geser nada dalam semitone (-48..48, default 0)")
    p_start.add_argument("--voice-index", type=float, default=VOICE_INDEX_DEFAULT,
                         help="index retrieval 0..1 (default 0 = mati; butuh file .index)")
    p_start.add_argument("--voice-protect", type=float, default=VOICE_PROTECT_DEFAULT,
                         help="proteksi konsonan 0..0.5 (0.5 = nonaktif)")
    p_start.add_argument("--voice-context", type=float, default=VOICE_CONTEXT_DEFAULT,
                         help="panjang konteks detik (default 0.4)")
    p_start.add_argument("--voice-in-gain", type=float, default=VOICE_GAIN_DEFAULT,
                         help="gain input dB (-60..24, default 0)")
    p_start.add_argument("--voice-out-gain", type=float, default=VOICE_GAIN_DEFAULT,
                         help="gain output dB (-60..24, default 0)")
    p_start.add_argument("--no-tune", action="store_true",
                         help="jangan ubah tuning low-latency VoiceLive; pakai setelan UI saat ini")
    p_start.add_argument("--no-voice", action="store_true")
    p_start.add_argument("--no-face", action="store_true")
    p_start.add_argument("--no-obs", action="store_true")
    p_start.add_argument("--voice-only", action="store_true", help="berhenti jika suara gagal disiapkan")
    p_start.add_argument("--open-ui", action="store_true", help="buka UI VoiceLive di browser")

    p_stop = sub.add_parser("stop", help="hentikan konversi suara + FaceLive (dan OBS dengan --all)")
    p_stop.add_argument("--all", action="store_true", help="tutup OBS juga")
    sub.add_parser("status", help="lihat status realtime")
    sub.add_parser("models", help="daftar model suara")

    args = ap.parse_args()
    if args.cmd in (None, "start"):
        if args.cmd is None:
            args = p_start.parse_args([])
        return cmd_start(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "stop":
        return cmd_stop(args)
    if args.cmd == "models":
        return cmd_models(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
