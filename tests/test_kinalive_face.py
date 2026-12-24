"""Tes helper face tracking dan ketersediaan model/model swap."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from kinalive_face import (  # noqa: E402
    FACE_DIR, FACE_LANDMARKER_MODEL, _EYE_A, _EYE_B, _MOUTH_A, _MOUTH_B, _NOSE,
    face_from_mesh,
)


class FaceMeshTest(unittest.TestCase):
    def test_face_from_mesh_keypoints_and_bbox(self):
        pts = np.full((468, 2), 160.0, dtype=np.float32)
        pts[_EYE_A[0]] = (100, 100)
        pts[_EYE_A[1]] = (120, 100)
        pts[_EYE_B[0]] = (200, 100)
        pts[_EYE_B[1]] = (220, 100)
        pts[_NOSE] = (160, 150)
        pts[_MOUTH_A] = (140, 200)
        pts[_MOUTH_B] = (180, 200)
        target = face_from_mesh(pts)
        self.assertIsNotNone(target)
        kps = target.kps
        self.assertEqual(kps.shape, (5, 2))
        np.testing.assert_allclose(kps[0], (110, 100))
        np.testing.assert_allclose(kps[1], (210, 100))
        np.testing.assert_allclose(kps[2], (160, 150))
        np.testing.assert_allclose(kps[3], (140, 200))
        np.testing.assert_allclose(kps[4], (180, 200))
        self.assertEqual(target.det_score, 1.0)
        self.assertAlmostEqual(float(target.bbox[0]), 95.2, places=3)
        self.assertAlmostEqual(float(target.bbox[2]), 224.8, places=3)

    def test_face_from_mesh_rejects_degenerate(self):
        pts = np.full((468, 2), 160.0, dtype=np.float32)
        self.assertIsNone(face_from_mesh(pts))
        raw = np.full((468, 2), 160.0, dtype=np.float32)
        raw[_EYE_A[0]] = (10, 10)
        raw[_EYE_A[1]] = (10, 10)
        raw[_EYE_B[0]] = (212, 10)
        raw[_EYE_B[1]] = (212, 10)
        self.assertIsNone(face_from_mesh(raw))  # mata cukup jauh, mulut masih 0


class FaceAssetsTest(unittest.TestCase):
    def test_face_model_and_swapper_assets(self):
        self.assertTrue(FACE_LANDMARKER_MODEL.is_file() or FACE_DIR.is_dir())
        if FACE_DIR.is_dir():
            self.assertTrue(any((FACE_DIR / "models").glob("inswapper_128*.onnx")))
            self.assertTrue((ROOT / "assets" / "local" / "face" / "kina_face.png").is_file())


if __name__ == "__main__":
    unittest.main()
