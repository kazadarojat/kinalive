"""Tes chunk suara adaptif dan fallback DirectML -> CPU pada ensure_voice."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import kinalive_realtime as rt  # noqa: E402
from kinalive_voice import VoiceService, next_voice_chunk  # noqa: E402


def _status(**overrides):
    base = {
        "server": True, "state": "running", "chunk_ms": 60.0,
        "proc_ms": 30.0, "proc_p99": 40.0, "overruns": 0, "dropped_ms": 0.0,
    }
    base.update(overrides)
    return base


class NextVoiceChunkTest(unittest.TestCase):
    def test_normal_load_keeps_chunk(self):
        self.assertIsNone(next_voice_chunk(_status()))

    def test_overrun_or_drop_jumps_to_safe_chunk(self):
        st = _status(overruns=1, chunk_ms=60.0)
        self.assertEqual(next_voice_chunk(st, prev_overruns=0, prev_dropped_ms=0.0), 0.08)
        self.assertEqual(next_voice_chunk(_status(overruns=2), prev_overruns=1), 0.08)
        self.assertEqual(next_voice_chunk(_status(dropped_ms=12.0), prev_dropped_ms=0.0), 0.08)
        # Tanpa kenaikan overrun/drop, tidak memicu lagi.
        self.assertIsNone(next_voice_chunk(_status(overruns=2), prev_overruns=2))

    def test_proc_load_steps_up_and_caps_at_80ms(self):
        self.assertEqual(next_voice_chunk(_status(proc_ms=52.0)), 0.07)
        self.assertEqual(next_voice_chunk(_status(chunk_ms=70.0, proc_ms=60.0)), 0.08)
        self.assertEqual(next_voice_chunk(_status(chunk_ms=80.0, proc_ms=75.0)), None)
        # Batas p99 juga memicu langkah berikutnya walau p50 normal.
        self.assertEqual(next_voice_chunk(_status(proc_ms=30.0, proc_p99=59.0)), 0.07)

    def test_disabled_or_invalid_chunk_ignored(self):
        self.assertIsNone(next_voice_chunk(_status(chunk_ms=0.0)))
        self.assertIsNone(next_voice_chunk(_status(chunk_ms=80.0, proc_ms=79.0)))
        self.assertIsNone(next_voice_chunk({"chunk_ms": "rusak"}))


class PollStatusTest(unittest.TestCase):
    def _service(self, statuses):
        svc = VoiceService(log=lambda _m: None)
        seq = iter(statuses)
        current = {"value": next(seq)}

        def fake_status():
            return copy.deepcopy(current["value"])

        svc.status = fake_status
        return svc, current

    def test_poll_adapts_chunk_incrementally(self):
        svc, current = self._service([_status()])
        patches = []
        logs = []
        svc.log = logs.append

        def fake_http(method, path, body=None, **kwargs):
            patches.append((method, path, copy.deepcopy(body)))
            return {"ok": True}

        with mock.patch("kinalive_voice.rt.http_json", side_effect=fake_http):
            svc.poll_status()  # sampel awal hanya mengisi baseline
            self.assertEqual(patches, [])
            current["value"] = _status(proc_ms=52.0)  # p50 > 84% dari 60 ms
            out = svc.poll_status()
            self.assertEqual(patches, [("PATCH", "/settings?wait_ms=8000",
                                        {"model": {"chunk_sec": 0.07}})])
            self.assertEqual(out["chunk_ms"], 70.0)
            self.assertEqual(out["adapted_chunk_ms"], 70)
            self.assertTrue(any("70 ms" in line for line in logs))

            current["value"] = _status(chunk_ms=70.0, proc_ms=52.0)
            patches.clear()
            out = svc.poll_status()
            self.assertEqual(patches, [])
            self.assertNotIn("adapted_chunk_ms", out)

    def test_poll_overrun_jumps_to_80ms(self):
        svc, current = self._service([_status()])
        patches = []
        logs = []
        svc.log = logs.append

        def fake_http(method, path, body=None, **kwargs):
            patches.append(body)
            return {"ok": True}

        with mock.patch("kinalive_voice.rt.http_json", side_effect=fake_http):
            svc.poll_status()
            current["value"] = _status(overruns=2)
            out = svc.poll_status()
            self.assertEqual(patches, [{"model": {"chunk_sec": 0.08}}])
            self.assertEqual(out["adapted_chunk_ms"], 80)
            self.assertTrue(any("overrun 2" in line for line in logs))

    def test_poll_ignores_stopped_or_missing_server(self):
        svc, current = self._service([_status(state="stopped")])
        with mock.patch("kinalive_voice.rt.http_json") as http:
            svc.poll_status()
            http.assert_not_called()
        svc2 = VoiceService()
        svc2.status = lambda: {"server": False}
        with mock.patch("kinalive_voice.rt.http_json") as http:
            self.assertEqual(svc2.poll_status(), {"server": False})
            http.assert_not_called()


class _FakeVoiceApi:
    """Server suara palsu untuk menguji alur start/fallback backend."""

    def __init__(self, pre_state="stopped", pre_error="", directml_oom=True,
                 directml_raises=False):
        self.backend = "directml"
        self.pre_state = pre_state
        self.directml_oom = directml_oom
        self.directml_raises = directml_raises
        self.start_calls = 0
        self.stop_calls = 0
        self.patches = []
        self.status = {
            "state": pre_state,
            "last_error": pre_error,
            "engine": {"backend": self.backend},
            "perf": {},
        }

    def __call__(self, method, path, body=None, timeout=30.0, raw=None):
        if method == "GET" and path == "/settings":
            return {"settings": {
                "global": {"backend": self.backend},
                "model": {"chunk_sec": 0.06},
            }}
        if method == "PATCH" and path.startswith("/settings"):
            self.patches.append(copy.deepcopy(body or {}))
            g = (body or {}).get("global") or {}
            if "backend" in g:
                self.backend = g["backend"]
            return {"ok": True}
        if method == "GET" and path == "/audio/devices":
            return {"devices": [
                {"id": "mic1", "name": "Mic", "input": True, "default_input": True},
                {"id": "out1", "name": "CABLE Input (VB-Audio)", "output": True,
                 "default_output": True},
            ]}
        if method == "PUT" and path.startswith("/route"):
            return {"ok": True}
        if method == "GET" and path == "/status":
            return copy.deepcopy(self.status)
        if method == "POST" and path.startswith("/start"):
            self.start_calls += 1
            if self.backend == "directml" and self.directml_raises:
                raise RuntimeError("HTTP 500 POST /start: gagal membuat engine")
            if self.backend == "directml" and self.directml_oom:
                self.status = {
                    "state": "error",
                    "last_error": "RuntimeError: DirectML out of memory",
                    "engine": {"backend": "directml"},
                    "perf": {},
                }
            else:
                self.status = {
                    "state": "running",
                    "last_error": None,
                    "engine": {"backend": self.backend, "chunk_sec": 0.06,
                               "latency_sec": 0.02},
                    "perf": {"proc_ms_p50": 30.0},
                }
            return {"ok": True}
        if method == "POST" and path.startswith("/stop"):
            self.stop_calls += 1
            self.status = {"state": "stopped", "last_error": "", "engine": {}, "perf": {}}
            return {"ok": True}
        raise AssertionError(f"Panggilan tak terduga: {method} {path}")


def _voice_args(**overrides):
    args = SimpleNamespace(
        import_model=None, model=None, sample="tsukuyomi", backend="directml",
        voice_chunk=0.06, voice_threads=4, no_tune=True, mic=None, out=None,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class EnsureVoiceFallbackTest(unittest.TestCase):
    def _run(self, fake, args=None):
        logs: list[str] = []
        args = args or _voice_args()
        with mock.patch.object(rt, "ensure_server", return_value=None), \
                mock.patch.object(rt, "ensure_model", return_value="model-1"), \
                mock.patch.object(rt, "http_json", side_effect=fake), \
                mock.patch.object(rt, "log", side_effect=logs.append), \
                mock.patch.object(rt.time, "sleep", return_value=None):
            result = rt.ensure_voice(args)
        return result, logs

    def test_directml_async_oom_after_http_200_falls_back_to_cpu(self):
        fake = _FakeVoiceApi(directml_oom=True)
        result, logs = self._run(fake)
        self.assertEqual(result["backend"], "cpu")
        self.assertEqual(fake.backend, "cpu")
        self.assertEqual(fake.start_calls, 2)
        self.assertIn({"global": {"backend": "cpu"}}, fake.patches)
        self.assertTrue(any("fallback ke CPU" in line for line in logs))

    def test_directml_start_exception_falls_back_to_cpu(self):
        fake = _FakeVoiceApi(directml_oom=False, directml_raises=True)
        result, logs = self._run(fake)
        self.assertEqual(result["backend"], "cpu")
        self.assertEqual(fake.start_calls, 2)
        self.assertTrue(any("fallback ke CPU" in line for line in logs))

    def test_previous_directml_oom_goes_straight_to_cpu(self):
        fake = _FakeVoiceApi(
            pre_state="error", pre_error="DirectML out of memory", directml_oom=True,
        )
        result, logs = self._run(fake)
        self.assertEqual(result["backend"], "cpu")
        self.assertEqual(fake.start_calls, 1)
        self.assertIn({"global": {"backend": "cpu"}}, fake.patches)
        self.assertTrue(any("memakai CPU" in line for line in logs))

    def test_previous_oom_with_saved_cpu_backend_still_uses_cpu(self):
        fake = _FakeVoiceApi(
            pre_state="error", pre_error="DirectML out of memory", directml_oom=True,
        )
        fake.backend = "cpu"  # setelan tersimpan sudah CPU, error terakhir berasal dari DirectML
        fake.status = {
            "state": "error", "last_error": "DirectML out of memory",
            "engine": {"backend": "directml"}, "perf": {},
        }
        result, logs = self._run(fake)
        self.assertEqual(result["backend"], "cpu")
        self.assertEqual(fake.backend, "cpu")
        self.assertEqual(fake.start_calls, 1)
        self.assertTrue(any("memakai CPU" in line for line in logs))

    def test_running_with_other_backend_is_restarted(self):
        fake = _FakeVoiceApi(pre_state="running", directml_oom=False)
        fake.backend = "cpu"
        fake.status = {
            "state": "running", "last_error": None,
            "engine": {"backend": "cpu"}, "perf": {"proc_ms_p50": 30.0},
        }
        result, logs = self._run(fake)
        self.assertEqual(fake.stop_calls, 1)
        self.assertEqual(fake.start_calls, 1)
        self.assertEqual(result["backend"], "directml")
        self.assertTrue(any("mulai ulang" in line for line in logs))

    def test_cpu_failure_raises_clear_error(self):
        fake = _FakeVoiceApi(pre_state="stopped", directml_oom=False)
        args = _voice_args(backend="cpu")

        def failing_start(method, path, body=None, timeout=30.0, raw=None):
            if method == "POST" and path.startswith("/start"):
                fake.status = {"state": "error", "last_error": "model rusak",
                               "engine": {"backend": "cpu"}, "perf": {}}
                return {"ok": True}
            return _FakeVoiceApi.__call__(fake, method, path, body=body, timeout=timeout, raw=raw)

        with self.assertRaises(RuntimeError) as ctx:
            self._run(failing_start, args=args)
        self.assertIn("VoiceLive gagal mulai", str(ctx.exception))
        self.assertIn("model rusak", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
