"""Tes jendela utama Kinalive secara offscreen (tanpa kamera/mic)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

import kinalive_app as appmod  # noqa: E402


class _DummyPipeline:
    def __init__(self):
        self.gen = 1
        self.configs: list[dict] = []
        self.sink = None
        self.stopped = False
        self.started = False

    def set_config(self, **kwargs):
        self.configs.append(dict(kwargs))

    def set_frame_sink(self, sink):
        self.sink = sink

    def start(self):
        self.started = True

    def stop(self, timeout=6.0):
        self.stopped = True
        return True


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qapp = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.settings_path = Path(self.tmp.name) / "settings.json"
        self._old_env = os.environ.get("KINALIVE_APP_SETTINGS")
        os.environ["KINALIVE_APP_SETTINGS"] = str(self.settings_path)
        self._old_camera_list = appmod.list_camera_devices
        appmod.list_camera_devices = lambda: [
            (0, "HD Webcam"), (1, "VTubeStudioCam"), (2, "OBS Virtual Camera"),
        ]
        self.settings_path.write_text(json.dumps({
            "stream_url": "rtmp://live.example.com/app/SUPER_SECRET_KEY",
            "stream_size": "720x1280",
            "stream_bitrate": 3456,
            "camera_index": 1,
            "camera_name": "VTubeStudioCam",
        }), encoding="utf-8")

    def tearDown(self):
        appmod.list_camera_devices = self._old_camera_list
        if self._old_env is None:
            os.environ.pop("KINALIVE_APP_SETTINGS", None)
        else:
            os.environ["KINALIVE_APP_SETTINGS"] = self._old_env
        self.tmp.cleanup()

    def _make_window(self):
        w = appmod.MainWindow()
        self.addCleanup(self._safe_close, w)
        return w

    @staticmethod
    def _safe_close(w):
        w._voice_touched = False
        w.close()
        w.deleteLater()
        QApplication.processEvents()

    def test_sanitize_stream_url(self):
        self.assertEqual(appmod._sanitize_stream_url("rtmp://host:1935/live/SECRET"), "rtmp://host:1935")
        self.assertEqual(appmod._sanitize_stream_url("rtmps://host/app?key=SECRET"), "rtmps://host")
        self.assertEqual(appmod._sanitize_stream_url(""), "")
        self.assertEqual(appmod._sanitize_stream_url("bukan url"), "")

    def test_window_tabs_defaults_and_settings_privacy(self):
        w = self._make_window()
        self.assertEqual(w.tabs.count(), 3)
        self.assertIn("Tubuh", w.tabs.tabText(0))
        self.assertEqual(w.tabs.tabText(1), "Suara")
        self.assertEqual(w.tabs.tabText(2), "Live")
        self.assertEqual(w.waist_slider.value(), 30)
        self.assertEqual(w.arms_slider.value(), 15)
        self.assertEqual(w.legs_slider.value(), 12)
        self.assertEqual(w.leg_length_slider.value(), 5)
        self.assertTrue(w.hair_swap_cb.isChecked())
        self.assertEqual(w.hair_slider.value(), 100)
        self.assertEqual(w.mouth_slider.value(), 0)
        self.assertEqual(w.forehead_slider.value(), 100)
        self.assertEqual(w.opacity_slider.value(), 100)
        self.assertTrue(w.enhance_cb.isChecked())
        self.assertEqual(w.chunk_combo.currentData(), 80)
        self.assertEqual(w.chunk_combo.itemData(0), 80)
        self.assertEqual(w.chunk_combo.itemData(1), 60)
        # URL ber-key di disk disanitasi saat dimuat
        self.assertEqual(w.url_edit.text(), "rtmp://live.example.com")
        self.assertEqual(w.bitrate_spin.value(), 3456)
        self.assertEqual(w._stream_size_key(), "720x1280")
        self.assertTrue(w.face_path_label.text().startswith("Foto:"))

        w.key_edit.setText("KEY_HANYA_DI_MEMORI")
        w.close()
        saved = self.settings_path.read_text(encoding="utf-8")
        self.assertNotIn("SUPER_SECRET_KEY", saved)
        self.assertNotIn("KEY_HANYA_DI_MEMORI", saved)
        data = json.loads(saved)
        self.assertNotIn("stream_key", data)
        self.assertEqual(data["stream_url"], "rtmp://live.example.com")
        self.assertEqual(data["stream_size"], "720x1280")
        self.assertEqual(data["hair_swap"], True)
        self.assertEqual(data["enhance"], True)

    def test_hair_settings_saved_and_hair_controls_follow_face_swap(self):
        w = self._make_window()
        w._voice_touched = True
        dummy = _DummyPipeline()
        w.pipeline = dummy
        self.assertTrue(w.hair_swap_cb.isEnabled())
        self.assertTrue(w.hair_slider.isEnabled())
        w.hair_slider.setValue(55)
        self.assertAlmostEqual(dummy.configs[-1].get("hair_strength"), 0.55, places=2)
        w.hair_swap_cb.setChecked(False)
        self.assertIs(dummy.configs[-1].get("hair_swap"), False)
        self.assertFalse(w.hair_slider.isEnabled())
        w.hair_swap_cb.setChecked(True)
        self.assertIs(dummy.configs[-1].get("hair_swap"), True)
        w.face_swap_cb.setChecked(False)
        self.assertFalse(w.hair_swap_cb.isEnabled())
        self.assertFalse(w.hair_slider.isEnabled())
        w.face_swap_cb.setChecked(True)
        self.assertTrue(w.hair_swap_cb.isEnabled())
        self.assertTrue(w.hair_slider.isEnabled())
        w.pipeline = None
        w.close()
        data = json.loads(self.settings_path.read_text(encoding="utf-8"))
        self.assertEqual(data["hair_swap"], True)
        self.assertEqual(data["hair_strength"], 55)

    def test_face_parity_sliders_push_to_pipeline_and_persist(self):
        w = self._make_window()
        dummy = _DummyPipeline()
        w.pipeline = dummy
        w.mouth_slider.setValue(70)
        self.assertAlmostEqual(dummy.configs[-1].get("mouth_mask"), 0.70, places=2)
        w.forehead_slider.setValue(45)
        self.assertAlmostEqual(dummy.configs[-1].get("forehead"), 0.45, places=2)
        w.opacity_slider.setValue(80)
        self.assertAlmostEqual(dummy.configs[-1].get("opacity"), 0.80, places=2)
        self.assertEqual(w._visual_config()["mouth_mask"], 0.70)
        self.assertEqual(w._visual_config()["forehead"], 0.45)
        self.assertEqual(w._visual_config()["opacity"], 0.80)
        w.face_swap_cb.setChecked(False)
        self.assertFalse(w.mouth_slider.isEnabled())
        self.assertFalse(w.forehead_slider.isEnabled())
        self.assertFalse(w.opacity_slider.isEnabled())
        w.face_swap_cb.setChecked(True)
        self.assertTrue(w.mouth_slider.isEnabled())
        self.assertTrue(w.forehead_slider.isEnabled())
        self.assertTrue(w.opacity_slider.isEnabled())
        w.pipeline = None
        w.close()
        data = json.loads(self.settings_path.read_text(encoding="utf-8"))
        self.assertEqual(data["mouth_mask"], 70)
        self.assertEqual(data["forehead"], 45)
        self.assertEqual(data["opacity"], 80)
        w2 = self._make_window()
        w2._voice_touched = False
        self.assertEqual(w2.mouth_slider.value(), 70)
        self.assertEqual(w2.forehead_slider.value(), 45)
        self.assertEqual(w2.opacity_slider.value(), 80)

    def test_slider_and_face_push_to_pipeline(self):
        w = self._make_window()
        dummy = _DummyPipeline()
        w.pipeline = dummy
        w.waist_slider.setValue(55)
        self.assertEqual(dummy.configs[-1].get("waist"), 55)
        w.mirror_cb.setChecked(False)
        self.assertIs(dummy.configs[-1].get("mirror"), False)
        w.enhance_cb.setChecked(False)
        self.assertIs(dummy.configs[-1].get("enhance"), False)
        w.enhance_cb.setChecked(True)
        self.assertIs(dummy.configs[-1].get("enhance"), True)
        w._set_face_path(str(ROOT / "assets" / "local" / "face" / "kina_face.png"))
        self.assertTrue(dummy.configs[-1]["face_path"].endswith("kina_face.png"))
        self.assertGreaterEqual(dummy.configs[-1]["face_gen"], 1)
        w._reset_body()
        self.assertEqual(dummy.configs[-1].get("waist"), 0)
        self.assertEqual(dummy.configs[-1].get("leg_length"), 0)
        w.pipeline = None

    def test_use_kina_face_same_path_does_not_reload(self):
        w = self._make_window()
        dummy = _DummyPipeline()
        w.pipeline = dummy
        before_gen = w._face_gen
        w._use_kina_face()
        self.assertEqual(w._face_gen, before_gen)
        self.assertEqual(dummy.configs, [])
        self.assertIn("sudah aktif", w.log_view.toPlainText())
        w.pipeline = None
        w._voice_touched = False
        w.close()

    def test_camera_selection_ui_and_persistence(self):
        w = self._make_window()
        labels = [w.camera_combo.itemText(i) for i in range(w.camera_combo.count())]
        self.assertEqual(labels, ["0 - HD Webcam", "1 - VTubeStudioCam", "2 - OBS Virtual Camera"])
        self.assertEqual(w._current_camera_index(), 1)
        self.assertEqual(w._current_camera_name(), "VTubeStudioCam")
        idx = w.camera_combo.findText("2 - OBS Virtual Camera")
        self.assertGreaterEqual(idx, 0)
        w.camera_combo.setCurrentIndex(idx)
        cfg = w._visual_config()
        self.assertEqual(cfg["camera_index"], 2)
        self.assertEqual(cfg["camera_name"], "OBS Virtual Camera")
        w._set_camera_running(True)
        self.assertFalse(w.camera_combo.isEnabled())
        self.assertFalse(w.cam_refresh_btn.isEnabled())
        w._set_camera_running(False)
        self.assertTrue(w.camera_combo.isEnabled())
        self.assertTrue(w.cam_refresh_btn.isEnabled())
        w._voice_touched = False
        w.close()
        data = json.loads(self.settings_path.read_text(encoding="utf-8"))
        self.assertEqual(data["camera_index"], 2)
        self.assertEqual(data["camera_name"], "OBS Virtual Camera")

        # Urutan perangkat berubah: pilihan tetap mengikuti nama kamera.
        appmod.list_camera_devices = lambda: [
            (0, "OBS Virtual Camera"), (1, "HD Webcam"), (2, "VTubeStudioCam"),
        ]
        w2 = self._make_window()
        self.assertEqual(w2._current_camera_name(), "OBS Virtual Camera")
        self.assertEqual(w2._current_camera_index(), 0)
        w2._voice_touched = False

    def test_refresh_cameras_preserves_selection_and_blocks_while_running(self):
        w = self._make_window()
        idx = w.camera_combo.findText("2 - OBS Virtual Camera")
        w.camera_combo.setCurrentIndex(idx)
        appmod.list_camera_devices = lambda: [(0, "OBS Virtual Camera"), (1, "HD Webcam")]
        w._refresh_cameras()
        self.assertEqual(w._current_camera_name(), "OBS Virtual Camera")
        self.assertEqual(w._current_camera_index(), 0)
        self.assertEqual(w.camera_combo.count(), 2)
        self.assertIn("Daftar kamera diperbarui", w.log_view.toPlainText())

        dummy = _DummyPipeline()
        w.pipeline = dummy
        w._refresh_cameras()
        self.assertIn("Hentikan kamera dulu", w.log_view.toPlainText())
        w.pipeline = None

    def test_voice_status_formatting(self):
        w = self._make_window()
        w._voice_touched = True
        w._on_voice_status({
            "server": True, "state": "running", "model": "model", "backend": "cpu",
            "chunk_ms": 60, "proc_ms": 30, "total_ms": 163.8, "overruns": 0, "dropped_ms": 0,
            "input_device": "Mic", "output_device": "Speakers", "last_error": None,
        })
        text = w.voice_status_label.text()
        self.assertIn("Suara aktif", text)
        self.assertIn("164 ms", text)
        self.assertIn("VB-Cable belum terpasang", text)
        self.assertIn("nada +0 st", text)
        self.assertIn("index 0%", text)
        self.assertIn("proteksi 0%", text)
        w._on_voice_status({
            "server": True, "state": "running", "model": "model", "backend": "cpu",
            "chunk_ms": 80, "proc_ms": 30, "total_ms": 160, "overruns": 0, "dropped_ms": 0,
            "pitch": -4.0, "index_ratio": 0.35, "protect": 0.125, "context_ms": 600.0,
            "input_gain_db": -1.0, "output_gain_db": 2.0,
            "input_device": "Mic", "output_device": "CABLE Input (VB-Audio)", "last_error": None,
        })
        text = w.voice_status_label.text()
        self.assertIn("nada -4 st", text)
        self.assertIn("index 35%", text)
        self.assertIn("proteksi 75%", text)
        self.assertIn("konteks 600 ms", text)
        self.assertIn("gain in -1 dB / out +2 dB", text)
        w._on_voice_status({
            "server": True, "state": "running", "model": "model", "backend": "cpu",
            "chunk_ms": 60, "proc_ms": 30, "total_ms": 160, "overruns": 2, "dropped_ms": 40,
            "input_device": "Mic", "output_device": "CABLE Input (VB-Audio)", "last_error": None,
        })
        text = w.voice_status_label.text()
        self.assertNotIn("VB-Cable belum terpasang", text)
        self.assertIn("overrun 2", text)
        w._on_voice_status({
            "server": True, "state": "running", "model": "model", "backend": "cpu",
            "chunk_ms": 80, "adapted_chunk_ms": 80, "proc_ms": 45, "total_ms": 160,
            "overruns": 0, "dropped_ms": 0,
            "input_device": "Mic", "output_device": "CABLE Input (VB-Audio)", "last_error": None,
        })
        text = w.voice_status_label.text()
        self.assertIn("dinaikkan otomatis ke 80 ms", text)
        self.assertEqual(w.chunk_combo.currentData(), 80)
        w._on_voice_status({
            "server": True, "state": "running", "model": "model", "backend": "cpu",
            "chunk_ms": 80, "proc_ms": 70, "total_ms": 160, "overruns": 3, "dropped_ms": 20,
            "overloaded": True,
            "input_device": "Mic", "output_device": "CABLE Input (VB-Audio)", "last_error": None,
        })
        text = w.voice_status_label.text()
        self.assertIn("CPU sibuk", text)
        self.assertNotIn("Chunk dinaikkan otomatis bila perlu", text)
        w._voice_touched = False

    def test_voice_tuning_profiles_persist_per_model_and_forward_on_start(self):
        w = self._make_window()
        w._voice_touched = True
        w._populate_models([
            {"id": "model-a", "name": "Model A", "has_f0": True, "has_index": True, "sample_rate": 48000},
            {"id": "model-b", "name": "Model B", "has_f0": True, "has_index": False},
        ], "model-a")
        self.assertIn("F0 aktif", w.model_info_label.text())
        self.assertIn("index tersedia", w.model_info_label.text())
        w.pitch_slider.setValue(-5)
        w.index_slider.setValue(40)
        w.protect_slider.setValue(60)
        w.context_combo.setCurrentIndex(w.context_combo.findData(600))
        w.in_gain_spin.setValue(-2)
        w.out_gain_spin.setValue(3)
        idx_b = w.model_combo.findData("model-b")
        w.model_combo.setCurrentIndex(idx_b)
        # Model B belum punya profil -> nilai netral, bukan sisa model A.
        self.assertEqual(w.pitch_slider.value(), 0)
        self.assertEqual(w.index_slider.value(), 0)
        self.assertEqual(w.protect_slider.value(), 0)
        self.assertEqual(w.context_combo.currentData(), 400)
        self.assertIn("tanpa index", w.model_info_label.text())
        w.pitch_slider.setValue(4)
        idx_a = w.model_combo.findData("model-a")
        w.model_combo.setCurrentIndex(idx_a)
        # Kembali ke model A memuat profilnya lagi.
        self.assertEqual(w.pitch_slider.value(), -5)
        self.assertEqual(w.index_slider.value(), 40)
        self.assertEqual(w.protect_slider.value(), 60)
        self.assertEqual(w.context_combo.currentData(), 600)
        self.assertEqual(w.in_gain_spin.value(), -2)
        self.assertEqual(w.out_gain_spin.value(), 3)

        calls = []

        class _FakeVoice:
            server_pid = None

            def start_conversion(self, **kwargs):
                calls.append(kwargs)
                return {
                    "model": kwargs.get("model"), "backend": kwargs.get("backend"),
                    "chunk_sec": kwargs.get("chunk"), "total_ms": 140.0,
                    "mic": "Mic", "out": "Speakers", "cable": False,
                }

            def poll_status(self):
                return {"server": False}

        w.voice = _FakeVoice()
        w._start_voice()
        deadline = time.time() + 2.0
        while time.time() < deadline and (not calls or w._voice_busy):
            QApplication.processEvents()
            time.sleep(0.01)
        QApplication.processEvents()
        self.assertEqual(len(calls), 1)
        kwargs = calls[0]
        self.assertEqual(kwargs["model"], "model-a")
        self.assertEqual(kwargs["pitch"], -5.0)
        self.assertAlmostEqual(kwargs["index"], 0.40)
        self.assertAlmostEqual(kwargs["protect"], 0.5 * (1.0 - 60.0 / 100.0))
        self.assertAlmostEqual(kwargs["context"], 0.6)
        self.assertEqual(kwargs["in_gain"], -2.0)
        self.assertEqual(kwargs["out_gain"], 3.0)
        # Tunggu thread polling selesai sebelum menutup jendela.
        deadline = time.time() + 2.0
        while time.time() < deadline and w._polling_voice:
            QApplication.processEvents()
            time.sleep(0.01)
        w.voice = appmod.VoiceService()
        w._voice_touched = False
        w.close()
        data = json.loads(self.settings_path.read_text(encoding="utf-8"))
        self.assertEqual(data["voice_pitch"], -5)
        self.assertEqual(data["voice_index"], 40)
        self.assertEqual(data["voice_protect"], 60)
        self.assertEqual(data["voice_context_ms"], 600)
        self.assertEqual(data["voice_in_gain"], -2)
        self.assertEqual(data["voice_out_gain"], 3)
        self.assertEqual(data["voice_profiles"]["model-a"]["pitch"], -5)
        self.assertEqual(data["voice_profiles"]["model-b"]["pitch"], 4)
        self.assertEqual(data["voice_profiles"]["model-b"]["index"], 0)

        w2 = self._make_window()
        w2._voice_touched = False
        self.assertEqual(w2.pitch_slider.value(), -5)
        self.assertEqual(w2.index_slider.value(), 40)
        self.assertEqual(w2.protect_slider.value(), 60)

    def test_import_index_task_done_logs_and_refreshes(self):
        w = self._make_window()
        w._voice_touched = True
        w._voice_busy = True
        called = []
        w._refresh_models = lambda: called.append(True)
        w._on_task_event("import_index", True, None)
        self.assertFalse(w._voice_busy)
        self.assertIn("Index model diunggah", w.log_view.toPlainText())
        self.assertEqual(called, [True])
        w._voice_busy = True
        w._on_task_event("import_index", False, "server menolak")
        self.assertFalse(w._voice_busy)
        self.assertIn("Impor index gagal: server menolak", w.log_view.toPlainText())
        self.assertIn("Impor index gagal", w.voice_status_label.text())
        w._voice_touched = False

    def test_old_chunk_60_migrates_to_80_unless_saved_with_new_version(self):
        self.settings_path.write_text(json.dumps({
            "stream_url": "rtmp://live.example.com",
            "voice_chunk_ms": 60,
        }), encoding="utf-8")
        w = self._make_window()
        self.assertEqual(w.chunk_combo.currentData(), 80)
        w._voice_touched = False
        w.close()
        saved = json.loads(self.settings_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["settings_version"], 2)
        self.assertEqual(saved["voice_chunk_ms"], 80)

        self.settings_path.write_text(json.dumps({
            "stream_url": "rtmp://live.example.com",
            "settings_version": 2,
            "voice_chunk_ms": 60,
        }), encoding="utf-8")
        w2 = self._make_window()
        self.assertEqual(w2.chunk_combo.currentData(), 60)
        w2._voice_touched = False

    def test_preview_coalescing_keeps_only_latest_frame(self):
        w = self._make_window()
        dummy = _DummyPipeline()
        w.pipeline = dummy
        rendered = []
        w._on_preview = lambda rgb, gen: rendered.append((rgb, gen))
        first = np.zeros((4, 4, 3), dtype=np.uint8)
        latest = np.ones((4, 4, 3), dtype=np.uint8)
        w._queue_preview(None, dummy.gen)
        w._queue_preview(first, dummy.gen)
        w._queue_preview(latest, dummy.gen)
        w._render_pending_preview()
        self.assertEqual(len(rendered), 1)
        self.assertTrue(np.array_equal(rendered[0][0], latest))
        self.assertEqual(rendered[0][1], dummy.gen)
        w._render_pending_preview()
        self.assertEqual(len(rendered), 1)
        w.pipeline = None

    def test_camera_start_stops_preview_timer_and_pending(self):
        w = self._make_window()
        dummy = _DummyPipeline()
        captured = []
        original = appmod.VisualPipeline
        appmod.VisualPipeline = lambda gen, cfg, **kwargs: (captured.append(kwargs), dummy)[1]
        try:
            w._start_camera()
            self.assertTrue(dummy.started)
            self.assertTrue(w._preview_timer.isActive())
            self.assertIs(w.pipeline, dummy)
            self.assertIs(captured[0]["on_preview"].__self__, w)
            self.assertIs(captured[0]["on_preview"].__func__, w._queue_preview.__func__)
            w._queue_preview(np.zeros((4, 4, 3), dtype=np.uint8), dummy.gen)
            self.assertIsNotNone(w._preview_pending)
            w._stop_camera()
            self.assertTrue(dummy.stopped)
            self.assertFalse(w._preview_timer.isActive())
            self.assertIsNone(w._preview_pending)
            self.assertIsNone(w.pipeline)
        finally:
            appmod.VisualPipeline = original
            w.pipeline = None

    def test_poll_voice_uses_adaptive_poll_status(self):
        w = self._make_window()
        w._voice_touched = True
        called = []

        class _FakeVoice:
            server_pid = None

            def poll_status(self):
                called.append(True)
                return {"server": False}

            def status(self):
                raise AssertionError("poll harus memakai poll_status adaptif")

        w.voice = _FakeVoice()
        w._poll_voice()
        deadline = time.time() + 2.0
        while time.time() < deadline and (not called or w._polling_voice):
            QApplication.processEvents()
            time.sleep(0.01)
        QApplication.processEvents()
        self.assertEqual(called, [True])
        self.assertFalse(w._polling_voice)
        w._voice_touched = False

    def test_worker_error_keeps_message_after_done(self):
        w = self._make_window()
        dummy = _DummyPipeline()
        w.pipeline = dummy
        w._on_worker_error("Kamera 0 tidak dapat dibuka.")
        w._on_worker_done(dummy.gen)
        self.assertIsNone(w.pipeline)
        self.assertTrue(w.preview_label.text().find("tidak dapat dibuka") >= 0)
        self.assertIn("tidak dapat dibuka", w.visual_status_label.text())
        self.assertTrue(w.cam_start_btn.isEnabled())
        self.assertFalse(w.cam_stop_btn.isEnabled())

    def test_live_start_and_stop_ui_flow(self):
        created = []

        class FakeStreamer:
            def __init__(self, url, size, fps=30, audio_device=None, bitrate_kbps=4500,
                         log=None, on_error=None):
                self.url = url
                self.size = size
                self.fps = fps
                self.audio_device = audio_device
                self.bitrate_kbps = bitrate_kbps
                self.frames = []
                self.started = False
                self.stopped = False
                created.append(self)

            def start(self):
                self.started = True

            def offer(self, frame):
                self.frames.append(frame)

            def stop(self):
                self.stopped = True

            def status(self):
                return {"running": self.started and not self.stopped, "frames": len(self.frames), "error": None}

        w = self._make_window()
        dummy = _DummyPipeline()
        w.pipeline = dummy
        w.camera_size = (640, 480)
        w.url_edit.setText("rtmp://live.example.com/app")
        w.key_edit.setText("KEY_RAHASIA")
        w.audio_check.setChecked(False)
        idx = w.size_combo.findData((720, 1280))
        w.size_combo.setCurrentIndex(idx)
        w.bitrate_spin.setValue(4000)
        original = appmod.RtmpStreamer
        appmod.RtmpStreamer = FakeStreamer
        try:
            w._start_live()
            self.assertEqual(len(created), 1)
            streamer = created[0]
            self.assertTrue(streamer.started)
            self.assertEqual(streamer.url, "rtmp://live.example.com/app/KEY_RAHASIA")
            self.assertEqual(streamer.size, (720, 1280))
            self.assertEqual(streamer.bitrate_kbps, 4000)
            self.assertIsNotNone(dummy.sink)
            self.assertIs(dummy.sink.__self__, streamer)
            self.assertFalse(w.live_start_btn.isEnabled())
            self.assertTrue(w.live_stop_btn.isEnabled())
            self.assertIn("mengirim", w.live_status_label.text())
            self.assertNotIn("KEY_RAHASIA", w.log_view.toPlainText())

            dummy.sink(b"frame")
            self.assertEqual(streamer.frames, [b"frame"])
            w._stop_live()
            self.assertIsNone(dummy.sink)
            deadline = time.time() + 3.0
            while time.time() < deadline:
                QApplication.processEvents()
                if streamer.stopped and "berhenti" in w.live_status_label.text():
                    break
                time.sleep(0.02)
            QApplication.processEvents()
            self.assertTrue(streamer.stopped)
            self.assertIn("berhenti", w.live_status_label.text())
            self.assertTrue(w.live_start_btn.isEnabled())
            self.assertFalse(w.live_stop_btn.isEnabled())
        finally:
            appmod.RtmpStreamer = original
            w.pipeline = None


if __name__ == "__main__":
    unittest.main()
