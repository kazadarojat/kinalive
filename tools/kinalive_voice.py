"""Layanan suara realtime untuk aplikasi Kinalive.

Membungkus fungsi orkestrator di ``kinalive_realtime`` (server VCClient,
pilihan model, tuning latensi CPU, routing perangkat) tanpa membuka OBS.
"""
from __future__ import annotations

import os
import subprocess
import urllib.parse
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

try:
    import kinalive_realtime as rt
except ImportError:  # saat diimpor sebagai tools.kinalive_voice
    from tools import kinalive_realtime as rt

VOICE_CHUNK_STEPS = (0.06, 0.07, 0.08)


def next_voice_chunk(status: dict, prev_overruns: int = 0,
                     prev_dropped_ms: float = 0.0) -> float | None:
    """Tentukan chunk berikutnya (detik) agar suara tidak patah-patah."""
    try:
        chunk_ms = float(status.get("chunk_ms") or 0.0)
    except Exception:
        return None
    if chunk_ms <= 0.0 or chunk_ms >= 79.5:
        return None
    overruns = int(status.get("overruns") or 0)
    dropped = float(status.get("dropped_ms") or 0.0)
    if overruns > prev_overruns or dropped > prev_dropped_ms + 1.0:
        return 0.08
    proc50 = float(status.get("proc_ms") or 0.0)
    proc99 = float(status.get("proc_p99") or 0.0)
    overloaded = (proc50 > 0.84 * chunk_ms
                  or (proc99 > 0.0 and proc99 > 0.96 * chunk_ms))
    if overloaded:
        for step in VOICE_CHUNK_STEPS:
            if step * 1000.0 > chunk_ms + 0.5:
                return step
        return 0.08
    return None


class VoiceService:
    def __init__(self, log: Callable[[str], None] | None = None):
        self.log = log or (lambda _m: None)
        self.server_pid: int | None = None
        self._watch_chunk_ms: float | None = None
        self._watch_overruns = 0
        self._watch_dropped = 0.0

    def _say(self, msg: str) -> None:
        self.log(msg)

    def _bind_log(self) -> None:
        rt.log = self._say

    def _record_server(self, pid: int | None) -> None:
        if pid:
            self.server_pid = pid
            state = rt.load_state()
            state["vc_pid"] = pid
            rt.save_state(state)

    def ensure_server(self) -> bool:
        self._bind_log()
        if rt.server_up():
            return True
        pid = rt.ensure_server()
        self._record_server(pid)
        return rt.server_up()

    def list_models(self) -> tuple[list[dict], str | None]:
        self.ensure_server()
        data = rt.http_json("GET", "/models", timeout=5)
        return list(data.get("models") or []), data.get("selected")

    def start_conversion(self, model: str | None = None, backend: str = "cpu",
                         chunk: float = 0.06, threads: int = 0,
                         mic: str | None = None, out: str | None = None,
                         import_model: str | None = None) -> dict:
        self._bind_log()
        args = SimpleNamespace(
            import_model=import_model,
            model=model or None,
            sample=rt.DEFAULT_SAMPLE,
            backend=backend or "cpu",
            voice_chunk=float(chunk),
            voice_threads=int(threads or 0),
            no_tune=False,
            mic=mic,
            out=out,
        )
        result = rt.ensure_voice(args)
        pid = result.get("server_pid")
        if pid:
            self._record_server(pid)
        elif self.server_pid:
            result["server_pid"] = self.server_pid
        state = rt.load_state()
        state["voice"] = dict(result)
        if self.server_pid:
            state["vc_pid"] = self.server_pid
        rt.save_state(state)
        self._reset_watch()
        return result

    def upload_model(self, path: str) -> str:
        self._bind_log()
        self.ensure_server()
        file_path = Path(path)
        if not file_path.is_file():
            raise RuntimeError(f"File model tidak ada: {path}")
        raw = file_path.read_bytes()
        res = rt.http_json(
            "POST",
            f"/models/upload?name={urllib.parse.quote(file_path.stem)}",
            raw=raw,
            timeout=180,
        )
        model_id = (res.get("model") or {}).get("id")
        if not model_id:
            raise RuntimeError("Upload model gagal: server tidak mengembalikan id model.")
        rt.select_model(model_id)
        return model_id

    def stop_conversion(self) -> None:
        self._bind_log()
        self._reset_watch()
        if not rt.server_up():
            return
        try:
            rt.http_json("POST", "/stop?wait_ms=3000", {}, timeout=10)
            self._say("[Suara] Konversi dihentikan; mikrofon dan output dilepas.")
        except Exception as exc:
            self._say(f"[Suara] Gagal menghentikan konversi: {exc}")

    def _reset_watch(self) -> None:
        self._watch_chunk_ms = None
        self._watch_overruns = 0
        self._watch_dropped = 0.0

    def status(self) -> dict:
        if not rt.server_up():
            return {"server": False}
        try:
            st = rt.http_json("GET", "/status", timeout=2.5)
            models = rt.http_json("GET", "/models", timeout=2.5)
            try:
                devices = rt.http_json("GET", "/audio/devices", timeout=2.5).get("devices", [])
            except Exception:
                devices = []
        except Exception as exc:
            return {"server": True, "error": str(exc)}
        eng = st.get("engine") or {}
        perf = st.get("perf") or {}
        route = st.get("route") or {}
        name_by_id = {str(d.get("id")): d.get("name") for d in devices if d.get("id")}
        in_dev = route.get("input_device")
        out_dev = route.get("output_device")
        chunk_sec = float(eng.get("chunk_sec") or 0.0)
        return {
            "server": True,
            "state": st.get("state"),
            "model": models.get("selected"),
            "backend": eng.get("backend"),
            "chunk_ms": chunk_sec * 1000.0,
            "proc_ms": float(perf.get("proc_ms_p50") or 0.0),
            "proc_p99": float(perf.get("proc_ms_p99") or 0.0),
            "proc_max": float(perf.get("proc_ms_max") or 0.0),
            "blocks": int(perf.get("blocks") or 0),
            "total_ms": rt.estimate_total_ms(st),
            "overruns": int(perf.get("deadline_misses") or 0),
            "dropped_ms": float(perf.get("input_dropped_ms") or 0.0),
            "input_device": name_by_id.get(str(in_dev), in_dev),
            "output_device": name_by_id.get(str(out_dev), out_dev),
            "last_error": st.get("last_error"),
        }

    def poll_status(self) -> dict:
        """Ambil status dan naikkan chunk otomatis bila CPU mulai kewalahan."""
        status = self.status()
        if not status.get("server") or status.get("error"):
            return status
        if status.get("state") != "running":
            self._watch_chunk_ms = None
            return status
        chunk_ms = float(status.get("chunk_ms") or 0.0)
        overruns = int(status.get("overruns") or 0)
        dropped = float(status.get("dropped_ms") or 0.0)
        if self._watch_chunk_ms is None or abs(chunk_ms - self._watch_chunk_ms) > 0.5:
            self._watch_chunk_ms = chunk_ms
            self._watch_overruns = overruns
            self._watch_dropped = dropped
            return status
        target = next_voice_chunk(status, self._watch_overruns, self._watch_dropped)
        self._watch_overruns = overruns
        self._watch_dropped = dropped
        if target is None or target * 1000.0 <= chunk_ms + 0.5:
            return status
        try:
            rt.http_json("PATCH", "/settings?wait_ms=8000",
                         {"model": {"chunk_sec": round(float(target), 2)}})
        except Exception as exc:
            self._say(f"[Suara] Gagal menyesuaikan chunk otomatis: {exc}")
            return status
        self._watch_chunk_ms = target * 1000.0
        self._watch_overruns = overruns
        self._watch_dropped = dropped
        status["chunk_ms"] = target * 1000.0
        status["adapted_chunk_ms"] = round(target * 1000.0)
        self._say(
            f"[Suara] CPU sibuk (proses {float(status.get('proc_ms') or 0):.0f} ms, "
            f"overrun {overruns}, drop {dropped:.0f} ms); chunk dinaikkan otomatis "
            f"ke {target * 1000.0:.0f} ms agar suara tidak patah-patah."
        )
        return status

    def shutdown(self) -> None:
        """Hentikan konversi dan matikan server bila aplikasi yang menyalakannya."""
        self.stop_conversion()
        pid = self.server_pid
        self.server_pid = None
        if pid and rt.pid_alive(pid):
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                try:
                    os.kill(int(pid), 15)
                except OSError:
                    pass
            try:
                state = rt.load_state()
                if state.get("vc_pid") == pid:
                    state["vc_pid"] = None
                    rt.save_state(state)
            except Exception:
                pass
            self._say("[Suara] Server VoiceLive dimatikan.")
