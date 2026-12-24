"""Tes warp tubuh dan parameter reshape (tanpa kamera)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from kinalive_body import (  # noqa: E402
    BodyPose, L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST,
    R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST,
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


if __name__ == "__main__":
    unittest.main()
