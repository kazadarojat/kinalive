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


class VoiceService:
    def __init__(self, log: Callable[[str], None] | None = None):
        self.log = log or (lambda _m: None)
        self.server_pid: int | None = None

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
        if not rt.server_up():
            return
        try:
            rt.http_json("POST", "/stop?wait_ms=3000", {}, timeout=10)
            self._say("[Suara] Konversi dihentikan; mikrofon dan output dilepas.")
        except Exception as exc:
            self._say(f"[Suara] Gagal menghentikan konversi: {exc}")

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
            "total_ms": rt.estimate_total_ms(st),
            "overruns": int(perf.get("deadline_misses") or 0),
            "dropped_ms": float(perf.get("input_dropped_ms") or 0.0),
            "input_device": name_by_id.get(str(in_dev), in_dev),
            "output_device": name_by_id.get(str(out_dev), out_dev),
            "last_error": st.get("last_error"),
        }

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
