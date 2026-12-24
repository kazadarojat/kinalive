"""Tes filter gerak (One Euro), penstabil wajah/tubuh, dan daftar kamera."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import kinalive_visual as visual  # noqa: E402
from kinalive_body import BodyPose, BodyStabilizer  # noqa: E402
from kinalive_face import FaceStabilizer  # noqa: E402
from kinalive_stabilize import OneEuroFilter  # noqa: E402


class OneEuroTest(unittest.TestCase):
    def test_constant_noisy_signal_is_smoothed(self):
        flt = OneEuroFilter(min_cutoff=1.2, beta=0.01)
        raw = [100.0 + (4.0 if i % 2 else -4.0) for i in range(45)]
        out = [float(flt.filter(v, t=i / 30.0)) for i, v in enumerate(raw)]
        self.assertLess(float(np.std(out[10:])), 2.0)
        self.assertLess(float(np.std(out[10:])), float(np.std(raw)) * 0.6)

    def test_moving_signal_is_followed(self):
        flt = OneEuroFilter(min_cutoff=1.2, beta=0.01)
        x = np.zeros((5, 2), dtype=np.float32)
        x[:, 0] = np.arange(5) * 10.0
        out = None
        for i in range(25):
            out = flt.filter(x + np.array([i * 2.0, 0.0], dtype=np.float32), t=i / 30.0)
        assert out is not None
        target = x + np.array([24 * 2.0, 0.0], dtype=np.float32)
        self.assertLess(float(np.max(np.abs(out - target))), 12.0)


class FaceStabilizerTest(unittest.TestCase):
    @staticmethod
    def _target(offset: float, jitter: float = 0.0) -> SimpleNamespace:
        kps = np.array(
            [(100, 100), (160, 100), (130, 130), (110, 160), (150, 160)],
            dtype=np.float32,
        ) + np.array([offset + jitter, 0.0], dtype=np.float32)
        bbox = np.array([80, 70, 190, 190], dtype=np.float32) + np.array(
            [offset, 0.0, offset, 0.0], dtype=np.float32)
        angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
        oval = np.stack([130 + 55 * np.cos(angles), 125 + 65 * np.sin(angles)], axis=1)
        oval = oval.astype(np.float32) + np.array([offset + jitter, 0.0], dtype=np.float32)
        brows = np.array([(96, 88), (152, 88)], dtype=np.float32) + np.array(
            [offset + jitter, 0.0], dtype=np.float32)
        return SimpleNamespace(bbox=bbox, kps=kps, det_score=1.0, oval=oval, brows=brows)

    def test_jitter_is_reduced_and_motion_followed(self):
        stab = FaceStabilizer()
        raw_x, out_x = [], []
        for i in range(40):
            jitter = 3.0 if i % 2 else -3.0
            result = stab.update(self._target(0.0, jitter), now=i / 30.0)
            assert result is not None
            raw_x.append(100.0 + jitter)
            out_x.append(float(result.kps[0, 0]))
        self.assertLess(float(np.std(out_x[10:])), float(np.std(raw_x)) * 0.5)
        self.assertEqual(result.oval.shape, (36, 2))
        self.assertEqual(result.brows.shape, (2, 2))

        stab.reset()
        for i in range(25):
            result = stab.update(self._target(i * 2.0), now=i / 30.0)
        self.assertLess(abs(float(result.kps[0, 0]) - (100.0 + 48.0)), 12.0)
        self.assertIsNone(stab.update(None))


class BodyStabilizerTest(unittest.TestCase):
    @staticmethod
    def _pose(dx: float = 0.0) -> BodyPose:
        lm = np.zeros((33, 2), dtype=np.float32)
        lm[11] = (130 + dx, 140)
        lm[12] = (230 + dx, 140)
        lm[23] = (140 + dx, 260)
        lm[24] = (220 + dx, 260)
        mask = np.zeros((120, 160), dtype=np.float32)
        mask[30:100, 50 + int(dx):100 + int(dx)] = 1.0
        return BodyPose(
            landmarks=lm, visibility=np.ones(33, dtype=np.float32), mask=mask,
            radii={"torso": 50.0}, shoulder_width=100.0, height=120, width=160,
        )

    def test_step_change_is_spread_across_frames(self):
        stab = BodyStabilizer(tau=0.05)
        first = stab.update(self._pose(0.0), now=0.0)
        assert first is not None
        self.assertAlmostEqual(float(first.landmarks[11, 0]), 130.0, places=3)
        prev = 130.0
        for i in range(1, 8):
            sm = stab.update(self._pose(20.0), now=i / 30.0)
            assert sm is not None
            step = float(sm.landmarks[11, 0]) - prev
            self.assertGreater(step, 0.0)
            self.assertLess(step, 10.0)
            prev = float(sm.landmarks[11, 0])
        self.assertGreater(prev, 148.0)
        self.assertIsNone(stab.update(None, now=0.5))
        reset = stab.update(self._pose(5.0), now=0.6)
        assert reset is not None
        self.assertAlmostEqual(float(reset.landmarks[11, 0]), 135.0, places=3)


class LowLightTest(unittest.TestCase):
    def test_dark_frame_brightened_and_bright_frame_untouched(self):
        dark = np.full((60, 80, 3), (25, 20, 18), dtype=np.uint8)
        out = visual.enhance_low_light(dark)
        self.assertEqual(out.shape, dark.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(float(out[..., 0].mean()), float(dark[..., 0].mean()) + 8.0)
        bright = np.full((60, 80, 3), (220, 215, 210), dtype=np.uint8)
        self.assertIs(visual.enhance_low_light(bright), bright)


class CameraListTest(unittest.TestCase):
    def test_dshow_names_map_to_indices(self):
        old_names, old_probe = visual._dshow_video_names, visual._probe_cameras
        try:
            visual._dshow_video_names = lambda: ["HD Webcam", "OBS Virtual Camera"]
            devices = visual.list_camera_devices()
            self.assertEqual(devices, [(0, "HD Webcam"), (1, "OBS Virtual Camera")])

            visual._dshow_video_names = lambda: []
            visual._probe_cameras = lambda _max_probe: []
            devices = visual.list_camera_devices()
            self.assertEqual(len(devices), 4)
            self.assertEqual(devices[0], (0, "Kamera 0"))
        finally:
            visual._dshow_video_names = old_names
            visual._probe_cameras = old_probe


if __name__ == "__main__":
    unittest.main()
