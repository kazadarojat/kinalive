"""Tes chunk suara aman, restart bersih, dan fallback DirectML -> CPU pada ensure_voice."""
from __future__ import annotations

import copy
import sys
import tempfile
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
        self.assertIsNone(next_voice_chunk(_status(proc_ms=48.0, proc_p99=54.0)))

    def test_overrun_or_drop_jumps_directly_to_safe_chunk(self):
        st = _status(overruns=1, chunk_ms=60.0)
        self.assertEqual(next_voice_chunk(st, prev_overruns=0, prev_dropped_ms=0.0), 0.08)
        self.assertEqual(next_voice_chunk(_status(overruns=2), prev_overruns=1), 0.08)
        self.assertEqual(next_voice_chunk(_status(dropped_ms=12.0), prev_dropped_ms=0.0), 0.08)
        # Tanpa kenaikan overrun/drop, tidak memicu lagi.
        self.assertIsNone(next_voice_chunk(_status(overruns=2), prev_overruns=2))

    def test_proc_load_jumps_to_80ms_without_70ms_step(self):
        self.assertEqual(next_voice_chunk(_status(proc_ms=52.0)), 0.08)
        self.assertEqual(next_voice_chunk(_status(chunk_ms=70.0, proc_ms=60.0)), 0.08)
        self.assertEqual(next_voice_chunk(_status(proc_ms=30.0, proc_p99=59.0)), 0.08)
        self.assertIsNone(next_voice_chunk(_status(chunk_ms=80.0, proc_ms=75.0)))
        self.assertIsNone(next_voice_chunk(_status(chunk_ms=80.0, proc_ms=79.0)))

    def test_disabled_or_invalid_chunk_ignored(self):
        self.assertIsNone(next_voice_chunk(_status(chunk_ms=0.0)))
        self.assertIsNone(next_voice_chunk(_status(chunk_ms=80.0, proc_ms=79.0)))
        self.assertIsNone(next_voice_chunk({"chunk_ms": "rusak"}))


class PollStatusTest(unittest.TestCase):
    def _service(self, statuses):
        svc = VoiceService(log=lambda _m: None)
        seq = iter(statuses)
        current = {"value": None}

        def fake_status():
            try:
                current["value"] = next(seq)
            except StopIteration:
                pass
            return copy.deepcopy(current["value"])

        svc.status = fake_status
        return svc, current

    def test_poll_overload_restarts_once_at_safe_chunk(self):
        svc, current = self._service([_status(), _status(proc_ms=52.0)])
        logs: list[str] = []
        svc.log = logs.append
        calls: list[float] = []
        fresh = _status(chunk_ms=80.0, proc_ms=45.0)

        def fake_restart(target):
            calls.append(target)
            return {"chunk_sec": target}, copy.deepcopy(fresh)

        svc._last_start = {"model": "model", "backend": "cpu", "chunk": 0.06,
                           "threads": 8, "mic": None, "out": None, "import_model": None}
        svc._restart_with_chunk = fake_restart
        with mock.patch("kinalive_voice.rt.http_json") as http:
            initial = svc.poll_status()  # sampel awal hanya mengisi baseline
            self.assertEqual(initial["chunk_ms"], 60.0)
            self.assertNotIn("adapted_chunk_ms", initial)
            out = svc.poll_status()
            self.assertEqual(calls, [0.08])
            http.assert_not_called()  # tidak PATCH chunk saat konversi berjalan
        self.assertEqual(out["chunk_ms"], 80.0)
        self.assertEqual(out["adapted_chunk_ms"], 80)
        self.assertTrue(any("memulai ulang sekali pada chunk 80 ms" in line for line in logs))

        current["value"] = _status(chunk_ms=80.0, proc_ms=75.0, overruns=5)
        svc.status = lambda: copy.deepcopy(current["value"])
        out = svc.poll_status()  # baseline baru setelah chunk berubah
        self.assertEqual(calls, [0.08])
        self.assertNotIn("adapted_chunk_ms", out)
        current["value"] = _status(chunk_ms=80.0, proc_ms=78.0, overruns=6)
        out = svc.poll_status()
        self.assertEqual(calls, [0.08])
        self.assertNotIn("adapted_chunk_ms", out)

    def test_poll_overrun_restart_uses_80_and_no_live_patch(self):
        svc, current = self._service([_status(), _status(overruns=2)])
        logs: list[str] = []
        svc.log = logs.append
        calls: list[float] = []
        svc._last_start = {"model": "model", "backend": "cpu", "chunk": 0.06,
                           "threads": 8, "mic": None, "out": None, "import_model": None}

        def fake_restart(target):
            calls.append(target)
            return {"chunk_sec": target}, _status(chunk_ms=80.0)

        svc._restart_with_chunk = fake_restart
        with mock.patch("kinalive_voice.rt.http_json") as http:
            svc.poll_status()
            out = svc.poll_status()
            http.assert_not_called()
        self.assertEqual(calls, [0.08])
        self.assertEqual(out["adapted_chunk_ms"], 80)
        self.assertTrue(any("overrun 2" in line for line in logs))

    def test_poll_overload_without_start_context_only_warns_once(self):
        svc, current = self._service([_status(), _status(proc_ms=55.0)])
        logs: list[str] = []
        svc.log = logs.append
        svc.poll_status()
        out = svc.poll_status()
        self.assertTrue(out.get("overloaded"))
        self.assertNotIn("adapted_chunk_ms", out)
        current["value"] = _status(proc_ms=58.0, overruns=1)
        out = svc.poll_status()
        self.assertTrue(out.get("overloaded"))
        self.assertEqual(len([line for line in logs if "CPU sibuk" in line]), 1)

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

    def test_restart_with_chunk_preserves_args_and_persists(self):
        svc = VoiceService()
        svc._last_start = {"model": "model-x", "backend": "cpu", "chunk": 0.06,
                           "threads": 8, "mic": "Mic A", "out": "Spk B", "import_model": None}
        svc.status = lambda: _status(chunk_ms=80.0, proc_ms=45.0)
        result = {"model": "model-x", "backend": "cpu", "chunk_sec": 0.08, "total_ms": 160.0,
                  "mic": "Mic A", "out": "Spk B", "cable": False}
        with mock.patch.object(rt, "ensure_voice", return_value=result) as ensure, \
                mock.patch.object(rt, "load_state", return_value={}), \
                mock.patch.object(rt, "save_state") as save:
            called, fresh = svc._restart_with_chunk(0.08)
        args = ensure.call_args[0][0]
        self.assertAlmostEqual(args.voice_chunk, 0.08)
        self.assertEqual(args.backend, "cpu")
        self.assertEqual(args.model, "model-x")
        self.assertEqual(args.mic, "Mic A")
        self.assertEqual(args.out, "Spk B")
        self.assertEqual(called["chunk_sec"], 0.08)
        self.assertEqual(fresh["chunk_ms"], 80.0)
        self.assertEqual(svc._last_start["chunk"], 0.08)
        save.assert_called()


class _FakeVoiceApi:
    """Server suara palsu untuk menguji alur start/fallback backend."""

    def __init__(self, pre_state="stopped", pre_error="", directml_oom=True,
                 directml_raises=False, fast_overload=False):
        self.backend = "directml"
        self.chunk = 0.06
        self.pre_state = pre_state
        self.directml_oom = directml_oom
        self.directml_raises = directml_raises
        self.fast_overload = fast_overload
        self.start_calls = 0
        self.stop_calls = 0
        self.patches = []
        self.status = {
            "state": pre_state,
            "last_error": pre_error,
            "engine": {"backend": self.backend, "chunk_sec": self.chunk},
            "perf": {},
        }
        self.settings_global = {"backend": self.backend}
        self.settings_model = {"chunk_sec": self.chunk}

    def _running_status(self):
        if self.fast_overload and self.chunk < 0.075:
            perf = {"proc_ms_p50": 70.0, "proc_ms_p99": 75.0,
                    "deadline_misses": 2, "input_dropped_ms": 15.0}
        else:
            perf = {"proc_ms_p50": 30.0, "proc_ms_p99": 40.0}
        return {
            "state": "running",
            "last_error": None,
            "engine": {"backend": self.backend, "chunk_sec": self.chunk,
                       "latency_sec": 0.02},
            "perf": perf,
        }

    def __call__(self, method, path, body=None, timeout=30.0, raw=None):
        if method == "GET" and path == "/settings":
            g = copy.deepcopy(self.settings_global)
            g["backend"] = self.backend
            return {"settings": {"global": g, "model": copy.deepcopy(self.settings_model)}}
        if method == "PATCH" and path.startswith("/settings"):
            self.patches.append(copy.deepcopy(body or {}))
            g = (body or {}).get("global") or {}
            m = (body or {}).get("model") or {}
            if "backend" in g:
                self.backend = g["backend"]
            if "chunk_sec" in m:
                self.chunk = float(m["chunk_sec"])
            self.settings_global.update(copy.deepcopy(g))
            self.settings_model.update(copy.deepcopy(m))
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
                    "engine": {"backend": "directml", "chunk_sec": self.chunk},
                    "perf": {},
                }
            else:
                self.status = self._running_status()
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

    def test_startup_overload_at_60ms_restarts_cleanly_at_80ms(self):
        args = _voice_args(backend="cpu", voice_chunk=0.06, no_tune=False)
        fake = _FakeVoiceApi(pre_state="stopped", directml_oom=False, fast_overload=True)
        result, logs = self._run(fake, args=args)
        self.assertEqual(result["chunk_sec"], 0.08)
        self.assertEqual(fake.chunk, 0.08)
        self.assertEqual(fake.stop_calls, 1)
        self.assertEqual(fake.start_calls, 2)
        self.assertIn({"model": {"chunk_sec": 0.08}}, fake.patches)
        self.assertTrue(any("mulai ulang sekali dengan chunk 80 ms" in line for line in logs))

    def test_running_same_settings_not_restarted(self):
        args = _voice_args(backend="cpu", no_tune=True)
        fake = _FakeVoiceApi(pre_state="running", directml_oom=False)
        fake.backend = "cpu"
        fake.status = fake._running_status()
        result, logs = self._run(fake, args=args)
        self.assertEqual(fake.stop_calls, 0)
        self.assertEqual(fake.start_calls, 0)
        self.assertEqual(result["backend"], "cpu")
        self.assertTrue(any("sudah berjalan" in line for line in logs))

    def test_running_different_chunk_restarts_cleanly(self):
        args = _voice_args(backend="cpu", voice_chunk=0.08, no_tune=False)
        fake = _FakeVoiceApi(pre_state="running", directml_oom=False)
        fake.backend = "cpu"
        fake.status = fake._running_status()
        result, logs = self._run(fake, args=args)
        self.assertEqual(fake.stop_calls, 1)
        self.assertEqual(fake.start_calls, 1)
        self.assertEqual(fake.chunk, 0.08)
        self.assertEqual(result["chunk_sec"], 0.08)
        self.assertTrue(any("mulai ulang" in line for line in logs))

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

    def test_running_same_tuning_not_restarted(self):
        args = _voice_args(backend="cpu", voice_chunk=0.08, voice_threads=4, no_tune=False,
                           voice_pitch=0.0, voice_index=0.0, voice_protect=0.5,
                           voice_context=0.4, voice_in_gain=0.0, voice_out_gain=0.0)
        fake = _FakeVoiceApi(pre_state="running", directml_oom=False)
        fake.backend = "cpu"
        fake.chunk = 0.08
        fake.status = fake._running_status()
        fake.settings_global.update({
            "threads": 4, "crossfade_sec": 0.01, "sola_sec": 0.01,
            "precision": "default", "f0_mode": "rolling",
            "input_gain_db": 0.0, "output_gain_db": 0.0,
        })
        fake.settings_model.update({
            "chunk_sec": 0.08, "pitch_shift": 0.0, "index_ratio": 0.0,
            "protect": 0.5, "context_sec": 0.4,
        })
        result, logs = self._run(fake, args=args)
        self.assertEqual(fake.stop_calls, 0)
        self.assertEqual(fake.start_calls, 0)
        self.assertFalse(any(p for p in fake.patches if "model" in p or "global" in p))
        self.assertEqual(result["pitch_shift"], 0.0)
        self.assertEqual(result["protect"], 0.5)
        self.assertTrue(any("sudah berjalan" in line for line in logs))

    def test_running_changed_tuning_restarts_cleanly(self):
        args = _voice_args(backend="cpu", voice_chunk=0.08, voice_threads=4, no_tune=False,
                           voice_pitch=-6.0, voice_index=0.4, voice_protect=0.1,
                           voice_context=0.6, voice_in_gain=-2.0, voice_out_gain=3.0)
        fake = _FakeVoiceApi(pre_state="running", directml_oom=False)
        fake.backend = "cpu"
        fake.status = fake._running_status()
        fake.settings_global.update({
            "threads": 4, "crossfade_sec": 0.01, "sola_sec": 0.01,
            "precision": "default", "f0_mode": "rolling",
            "input_gain_db": 11.0, "output_gain_db": -18.0,
        })
        fake.settings_model.update({
            "pitch_shift": -18.0, "index_ratio": 0.0, "protect": 0.5, "context_sec": 0.4,
        })
        result, logs = self._run(fake, args=args)
        self.assertEqual(fake.stop_calls, 1)
        self.assertEqual(fake.start_calls, 1)
        self.assertEqual(fake.settings_model["pitch_shift"], -6.0)
        self.assertEqual(fake.settings_model["index_ratio"], 0.4)
        self.assertAlmostEqual(fake.settings_model["protect"], 0.1)
        self.assertEqual(fake.settings_model["context_sec"], 0.6)
        self.assertEqual(fake.settings_global["input_gain_db"], -2.0)
        self.assertEqual(fake.settings_global["output_gain_db"], 3.0)
        # Global dan model tidak pernah digabung dalam satu PATCH.
        for patch in fake.patches:
            self.assertFalse("global" in patch and "model" in patch)
        self.assertEqual(result["pitch_shift"], -6.0)
        self.assertEqual(result["index_ratio"], 0.4)
        self.assertTrue(any("mulai ulang" in line for line in logs))


class VoiceTuningTest(unittest.TestCase):
    def test_voice_targets_clamps_and_validates(self):
        args = SimpleNamespace(voice_pitch=99, voice_index=-1, voice_protect=-2,
                               voice_context=99, voice_in_gain=-99, voice_out_gain=99,
                               voice_precision="fp8", voice_f0_mode="ngawur")
        targets = rt.voice_targets(args)
        self.assertEqual(targets["pitch_shift"], 48.0)
        self.assertEqual(targets["index_ratio"], 0.0)
        self.assertEqual(targets["protect"], 0.0)
        self.assertEqual(targets["context_sec"], 10.0)
        self.assertEqual(targets["input_gain_db"], -60.0)
        self.assertEqual(targets["output_gain_db"], 24.0)
        self.assertEqual(targets["precision"], "default")
        self.assertEqual(targets["f0_mode"], "rolling")
        empty = rt.voice_targets(SimpleNamespace())
        self.assertEqual(empty["pitch_shift"], 0.0)
        self.assertEqual(empty["protect"], 0.5)
        self.assertEqual(empty["context_sec"], 0.4)

    def test_apply_voice_tuning_resets_stale_server_values(self):
        settings = {
            "global": {
                "threads": 2, "crossfade_sec": 0.01, "sola_sec": 0.01,
                "precision": "fp32", "f0_mode": "full",
                "input_gain_db": -18.0, "output_gain_db": 11.0,
            },
            "model": {
                "chunk_sec": 0.06, "pitch_shift": -18.0, "index_ratio": 0.0,
                "protect": 0.0, "context_sec": 0.4,
            },
        }
        patches = []
        args = SimpleNamespace(no_tune=False, voice_chunk=0.08, voice_threads=6,
                               voice_pitch=3.0, voice_index=0.5, voice_protect=0.2,
                               voice_context=0.6, voice_in_gain=1.0, voice_out_gain=-1.0,
                               voice_precision="fp16", voice_f0_mode="rolling")
        with mock.patch.object(rt, "http_json") as http, \
                mock.patch.object(rt, "log"):
            http.side_effect = lambda method, path, body=None, **kw: (
                {"settings": copy.deepcopy(settings)} if method == "GET"
                else (patches.append((path, copy.deepcopy(body))) or {"ok": True})
            )
            chunk = rt.apply_voice_tuning(args)
        self.assertEqual(chunk, 0.08)
        self.assertEqual(len(patches), 2)
        gpatch = patches[0][1]
        mpatch = patches[1][1]
        self.assertNotIn("model", gpatch)
        self.assertNotIn("global", mpatch)
        self.assertEqual(gpatch["global"]["precision"], "fp16")
        self.assertEqual(gpatch["global"]["f0_mode"], "rolling")
        self.assertEqual(gpatch["global"]["input_gain_db"], 1.0)
        self.assertEqual(gpatch["global"]["output_gain_db"], -1.0)
        self.assertEqual(gpatch["global"]["threads"], 6)
        self.assertEqual(mpatch["model"], {
            "chunk_sec": 0.08, "pitch_shift": 3.0, "index_ratio": 0.5,
            "protect": 0.2, "context_sec": 0.6,
        })

    def test_apply_voice_tuning_skips_when_no_tune(self):
        args = SimpleNamespace(no_tune=True, voice_chunk=0.06)
        with mock.patch.object(rt, "http_json",
                               return_value={"settings": {"model": {"chunk_sec": 0.07}}}) as http, \
                mock.patch.object(rt, "log"):
            chunk = rt.apply_voice_tuning(args)
        self.assertEqual(chunk, 0.07)
        self.assertEqual(http.call_count, 1)
        self.assertEqual(http.call_args[0][0], "GET")


class VoiceServiceParityTest(unittest.TestCase):
    def test_upload_index_endpoint_and_companion_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            pth = Path(tmp) / "kina.pth"
            pth.write_bytes(b"pth")
            self.assertIsNone(rt.companion_index(pth))
            idx = Path(tmp) / "kina.index"
            idx.write_bytes(b"index-bytes")
            self.assertEqual(rt.companion_index(pth), idx)
            with mock.patch.object(rt, "http_json", return_value={"ok": True}) as http, \
                    mock.patch.object(rt, "log"):
                rt.upload_index_file("model x", idx)
            method, path = http.call_args[0][:2]
            self.assertEqual(method, "PUT")
            self.assertEqual(path, "/models/model%20x/index")
            self.assertEqual(http.call_args[1]["raw"], b"index-bytes")

    def test_upload_model_uploads_companion_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            pth = Path(tmp) / "kina.pth"
            idx = Path(tmp) / "kina.index"
            pth.write_bytes(b"pth")
            idx.write_bytes(b"idx")
            calls = []

            def fake_http(method, path, body=None, timeout=30.0, raw=None):
                calls.append((method, path, raw))
                if path.startswith("/models/upload"):
                    return {"model": {"id": "m1"}}
                return {"ok": True}

            svc = VoiceService(log=lambda _m: None)
            with mock.patch.object(rt, "server_up", return_value=True), \
                    mock.patch.object(rt, "http_json", side_effect=fake_http), \
                    mock.patch.object(rt, "select_model") as select:
                model_id = svc.upload_model(str(pth))
            self.assertEqual(model_id, "m1")
            select.assert_called_once_with("m1")
            self.assertEqual(calls[0][0], "POST")
            self.assertTrue(calls[0][1].startswith("/models/upload?name=kina"))
            self.assertEqual(calls[1][0], "PUT")
            self.assertEqual(calls[1][1], "/models/m1/index")
            self.assertEqual(calls[1][2], b"idx")

    def test_start_conversion_forwards_tuning_and_status_reports_tuning(self):
        svc = VoiceService(log=lambda _m: None)
        captured = {}

        def fake_ensure_voice(args):
            captured["args"] = args
            return {"model": "m1", "backend": "cpu", "chunk_sec": 0.08}

        fake_http = mock.Mock(side_effect=lambda method, path, **kw: {
            "/status": {"state": "running", "engine": {"backend": "cpu", "chunk_sec": 0.08},
                        "perf": {"proc_ms_p50": 30.0, "proc_ms_p99": 40.0},
                        "route": {"input_device": "i", "output_device": "o"}},
            "/models": {"selected": "m1"},
            "/settings": {"settings": {
                "global": {"input_gain_db": -1.0, "output_gain_db": 2.0, "precision": "fp16"},
                "model": {"pitch_shift": -4.0, "index_ratio": 0.35, "protect": 0.2,
                          "context_sec": 0.6},
            }},
            "/audio/devices": {"devices": [
                {"id": "i", "name": "Mic"}, {"id": "o", "name": "Speakers"},
            ]},
        }[path])
        with mock.patch.object(rt, "ensure_voice", side_effect=fake_ensure_voice), \
                mock.patch.object(rt, "load_state", return_value={}), \
                mock.patch.object(rt, "save_state"), \
                mock.patch.object(rt, "server_up", return_value=True), \
                mock.patch.object(rt, "http_json", fake_http):
            svc.start_conversion(model="m1", backend="cpu", chunk=0.08, threads=6,
                                 pitch=-4.0, index=0.35, protect=0.2, context=0.6,
                                 in_gain=-1.0, out_gain=2.0)
            st = svc.status()
        args = captured["args"]
        self.assertEqual(args.voice_pitch, -4.0)
        self.assertEqual(args.voice_index, 0.35)
        self.assertEqual(args.voice_protect, 0.2)
        self.assertEqual(args.voice_context, 0.6)
        self.assertEqual(args.voice_in_gain, -1.0)
        self.assertEqual(args.voice_out_gain, 2.0)
        self.assertEqual(st["pitch"], -4.0)
        self.assertEqual(st["index_ratio"], 0.35)
        self.assertEqual(st["protect"], 0.2)
        self.assertEqual(st["context_ms"], 600.0)
        self.assertEqual(st["input_gain_db"], -1.0)
        self.assertEqual(st["output_gain_db"], 2.0)
        self.assertEqual(st["precision"], "fp16")

        # Restart otomatis karena overload mempertahankan tuning.
        captured.clear()
        with mock.patch.object(rt, "ensure_voice", side_effect=fake_ensure_voice), \
                mock.patch.object(rt, "load_state", return_value={}), \
                mock.patch.object(rt, "save_state"), \
                mock.patch.object(rt, "server_up", return_value=True), \
                mock.patch.object(rt, "http_json", fake_http):
            svc._restart_with_chunk(0.08)
        self.assertEqual(captured["args"].voice_pitch, -4.0)
        self.assertEqual(captured["args"].voice_index, 0.35)
        self.assertEqual(captured["args"].voice_protect, 0.2)
        self.assertEqual(captured["args"].voice_context, 0.6)
        self.assertEqual(captured["args"].voice_in_gain, -1.0)
        self.assertEqual(captured["args"].voice_out_gain, 2.0)


if __name__ == "__main__":
    unittest.main()
