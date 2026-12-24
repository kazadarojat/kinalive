"""Tes warp tubuh dan parameter reshape (tanpa kamera)."""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from kinalive_body import (  # noqa: E402
    BodyPose, BodyReshaper, BodyStabilizer, L_ANKLE, L_ELBOW, L_HIP, L_KNEE,
    L_SHOULDER, L_WRIST, R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST,
    ReshapeParams, build_pose, warp_body,
)


def _pose(h: int = 480, w: int = 360, with_mask: bool = True) -> BodyPose:
    lm = np.zeros((33, 2), dtype=np.float32)
    vis = np.ones(33, dtype=np.float32)
    lm[L_SHOULDER] = (130, 140)
    lm[R_SHOULDER] = (230, 140)
    lm[L_ELBOW] = (100, 200)
    lm[R_ELBOW] = (260, 200)
    lm[L_WRIST] = (95, 260)
    lm[R_WRIST] = (265, 260)
    lm[L_HIP] = (140, 260)
    lm[R_HIP] = (220, 260)
    lm[L_KNEE] = (145, 350)
    lm[R_KNEE] = (215, 350)
    lm[L_ANKLE] = (145, 450)
    lm[R_ANKLE] = (215, 450)
    mask = None
    if with_mask:
        mask = np.zeros((h, w), dtype=np.float32)
        mask[100:470, 115:245] = 1.0
    return BodyPose(
        landmarks=lm, visibility=vis, mask=mask,
        radii={"torso": 50.0},
        shoulder_width=100.0, height=h, width=w,
    )


def _white_width(row: np.ndarray, threshold: int = 128) -> int:
    cols = np.flatnonzero(row.mean(axis=1) > threshold)
    return int(cols.max() - cols.min() + 1) if cols.size else 0


class BodyReshapeTest(unittest.TestCase):
    def test_params_clamp_and_active(self):
        p = ReshapeParams(waist=2.0, arms=-1.0, legs=0.5, leg_length=0.0).clamped()
        self.assertEqual(p.waist, 1.0)
        self.assertEqual(p.arms, 0.0)
        self.assertEqual(p.legs, 0.5)
        self.assertTrue(p.active)
        self.assertFalse(ReshapeParams().active)
        self.assertFalse(ReshapeParams(0.004, 0.004, 0.004, 0.004).active)

    def test_build_pose_rejects_missing_shoulder(self):
        lm = np.zeros((33, 2), dtype=np.float32)
        vis = np.ones(33, dtype=np.float32)
        lm[L_SHOULDER] = (100, 100)
        lm[R_SHOULDER] = (200, 100)
        vis[R_SHOULDER] = 0.0
        self.assertIsNone(build_pose(lm, vis, None, 320, 480))
        vis[R_SHOULDER] = 1.0
        pose = build_pose(lm, vis, None, 320, 480)
        self.assertIsNotNone(pose)
        self.assertGreater(pose.shoulder_width, 90.0)

    def test_waist_squeeze_narrows_center(self):
        h, w = 480, 360
        frame = np.full((h, w, 3), 20, dtype=np.uint8)
        frame[:, 140:220] = 255
        pose = _pose(h, w)
        before = _white_width(frame[215])
        out = warp_body(frame, pose, ReshapeParams(waist=0.6))
        after = _white_width(out[215])
        self.assertEqual(before, 80)
        self.assertLess(after, before - 4, f"lebar pinggang: {before} -> {after}")
        # area jauh di luar tubuh tidak berubah
        np.testing.assert_array_equal(out[5, 5], frame[5, 5])
        self.assertEqual(out.shape, frame.shape)

    def test_inactive_returns_same_frame(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        out = warp_body(frame, _pose(240, 320), ReshapeParams())
        self.assertIs(out, frame)
        out_none = warp_body(frame, None, ReshapeParams(waist=0.5))
        self.assertIs(out_none, frame)

    def test_leg_length_extends_below_hip(self):
        h, w = 480, 360
        frame = np.full((h, w, 3), 20, dtype=np.uint8)
        frame[360:364, :] = 255
        pose = _pose(h, w, with_mask=False)
        before_row = int(np.argmax(frame.mean(axis=(1, 2))))
        out = warp_body(frame, pose, ReshapeParams(leg_length=1.0))
        after_row = int(np.argmax(out.mean(axis=(1, 2))))
        self.assertGreaterEqual(before_row, 360)
        self.assertGreater(after_row, before_row + 8, f"baris: {before_row} -> {after_row}")


class _FakeAsyncReshaper(BodyReshaper):
    """BodyReshaper async tanpa MediaPipe: inferensi palsu di worker."""

    def __init__(self, delay: float = 0.0, fail: bool = False):
        self.infer_interval_ms = 0.0
        self.log = lambda msg: self.logs.append(msg)
        self._async = True
        self._worker = None
        self._job_lock = threading.Lock()
        self._job_cond = threading.Condition(self._job_lock)
        self._pose_lock = threading.Lock()
        self._pending_frame = None
        self._pending_now = 0.0
        self._worker_stop = False
        self._infer_busy = False
        self._last_submit = -1e9
        self._latest_pose = None
        self._pose = None
        self._stabilizer = BodyStabilizer(tau=0.045)
        self._error_logged = False
        self.calls = 0
        self.delay = delay
        self.fail = fail
        self.logs: list[str] = []

    def _infer(self, frame, now):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("inferensi rusak")
        self._pose = _pose(frame.shape[0], frame.shape[1])

    def close(self):
        thread = self._worker
        if thread is not None:
            with self._job_lock:
                self._worker_stop = True
                self._pending_frame = None
                self._job_cond.notify_all()
            thread.join(timeout=2.0)
            self._worker = None


class AsyncBodyTest(unittest.TestCase):
    def test_process_does_not_wait_for_worker_inference(self):
        reshaper = _FakeAsyncReshaper(delay=0.12)
        frame = np.full((480, 360, 3), 120, dtype=np.uint8)
        params = ReshapeParams(waist=0.5)
        t0 = time.perf_counter()
        out, info = reshaper.process(frame, params, now=1.0)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.08)
        self.assertFalse(info["pose"])
        self.assertEqual(out.shape, frame.shape)
        deadline = time.time() + 2.0
        latest = None
        while time.time() < deadline:
            with reshaper._pose_lock:
                latest = reshaper._latest_pose
            if latest is not None:
                break
            time.sleep(0.01)
        self.assertIsNotNone(latest)
        self.assertGreaterEqual(reshaper.calls, 1)
        out2, info2 = reshaper.process(frame, params, now=1.1)
        self.assertTrue(info2["pose"])
        self.assertEqual(out2.shape, frame.shape)
        thread = reshaper._worker
        reshaper.close()
        self.assertFalse(thread.is_alive())
        self.assertIsNone(reshaper._worker)

    def test_worker_exception_logged_once_and_process_stays_alive(self):
        reshaper = _FakeAsyncReshaper(delay=0.1, fail=True)
        frame = np.full((480, 360, 3), 80, dtype=np.uint8)
        params = ReshapeParams(waist=0.5)
        for i in range(3):
            reshaper.process(frame, params, now=1.0 + i * 0.005)
            time.sleep(0.005)
        deadline = time.time() + 2.0
        while time.time() < deadline and reshaper.calls < 1:
            time.sleep(0.01)
        reshaper.close()
        self.assertEqual(reshaper.calls, 1)
        self.assertEqual(reshaper.logs, ["Body pose gagal: inferensi rusak"])
        self.assertIsNone(reshaper._latest_pose)

    def test_worker_keeps_only_latest_pending_frame(self):
        reshaper = _FakeAsyncReshaper(delay=0.2)
        reshaper.infer_interval_ms = 1000.0
        frame1 = np.full((480, 360, 3), 10, dtype=np.uint8)
        frame2 = np.full((480, 360, 3), 20, dtype=np.uint8)
        frame3 = np.full((480, 360, 3), 30, dtype=np.uint8)
        params = ReshapeParams(waist=0.5)
        reshaper.process(frame1, params, now=10.0)
        deadline = time.time() + 1.0
        busy = False
        while time.time() < deadline:
            with reshaper._job_lock:
                busy = reshaper._infer_busy
            if busy:
                break
            time.sleep(0.005)
        self.assertTrue(busy)
        reshaper.process(frame2, params, now=10.05)
        with reshaper._job_lock:
            pending = reshaper._pending_frame
        self.assertIsNotNone(pending)
        self.assertEqual(int(pending[0, 0, 0]), 20)
        reshaper.process(frame3, params, now=10.1)
        with reshaper._job_lock:
            pending_again = reshaper._pending_frame
        self.assertIs(pending_again, pending)
        reshaper.close()
        self.assertIsNone(reshaper._pending_frame)


if __name__ == "__main__":
    unittest.main()
