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
    FACE_DIR, FACE_LANDMARKER_MODEL, HAIR_SEGMENTER_MODEL,
    _EYE_A, _EYE_B, _EYE_IRIS_A, _EYE_IRIS_B, _MOUTH_A, _MOUTH_B, _NOSE,
    clean_hair_mask, face_from_mesh, warp_hair_layer,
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

    def test_face_from_mesh_478_prefers_iris_centers(self):
        pts = np.full((478, 2), 160.0, dtype=np.float32)
        pts[_EYE_A[0]] = (90, 120)
        pts[_EYE_A[1]] = (130, 120)
        pts[_EYE_B[0]] = (190, 120)
        pts[_EYE_B[1]] = (230, 120)
        iris_a = np.array([[104, 100], [108, 100], [110, 100], [112, 100], [116, 100]], dtype=np.float32)
        iris_b = np.array([[204, 100], [208, 100], [210, 100], [212, 100], [216, 100]], dtype=np.float32)
        pts[list(_EYE_IRIS_A)] = iris_a
        pts[list(_EYE_IRIS_B)] = iris_b
        pts[_NOSE] = (160, 150)
        pts[_MOUTH_A] = (140, 200)
        pts[_MOUTH_B] = (180, 200)
        target = face_from_mesh(pts)
        self.assertIsNotNone(target)
        np.testing.assert_allclose(target.kps[0], (110, 100))
        np.testing.assert_allclose(target.kps[1], (210, 100))
        np.testing.assert_allclose(target.kps[2], (160, 150))

    def test_face_from_mesh_rejects_degenerate(self):
        pts = np.full((468, 2), 160.0, dtype=np.float32)
        self.assertIsNone(face_from_mesh(pts))
        raw = np.full((468, 2), 160.0, dtype=np.float32)
        raw[_EYE_A[0]] = (10, 10)
        raw[_EYE_A[1]] = (10, 10)
        raw[_EYE_B[0]] = (212, 10)
        raw[_EYE_B[1]] = (212, 10)
        self.assertIsNone(face_from_mesh(raw))  # mata cukup jauh, mulut masih 0


class HairLayerTest(unittest.TestCase):
    def test_clean_hair_mask_soft_window_excludes_headdress(self):
        raw = np.full((240, 240), 255, dtype=np.uint8)
        bbox = np.array([70, 60, 170, 180], dtype=np.float32)
        kps = np.array([(95, 100), (145, 100), (120, 130), (100, 160), (140, 160)], dtype=np.float32)
        mask = clean_hair_mask(raw, bbox, kps)
        self.assertEqual(mask.shape, raw.shape)
        self.assertEqual(mask.dtype, np.uint8)
        # Dahi di dalam elips tetap penuh.
        self.assertGreater(int(mask[90, 120]), 200)
        # Di luar elips (hiasan kepala atas dan kerah bawah) kosong.
        self.assertEqual(int(mask[5, 120]), 0)
        self.assertEqual(int(mask[230, 120]), 0)
        # Tepi jendela bertahap (bukan potongan biner keras).
        edge = mask[40:100, 120]
        self.assertTrue(np.any((edge > 0) & (edge < 255)))

    def test_clean_hair_mask_keeps_soft_layer_without_raw_mask(self):
        empty = np.zeros((120, 120), dtype=np.uint8)
        bbox = np.array([30, 30, 90, 100], dtype=np.float32)
        kps = np.array([(45, 55), (75, 55), (60, 70), (48, 85), (72, 85)], dtype=np.float32)
        mask = clean_hair_mask(empty, bbox, kps)
        self.assertEqual(int(mask.max()), 0)

    def test_warp_hair_layer_follows_target_keypoints(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        hair = {
            "image": np.full((40, 40, 3), (0, 0, 255), dtype=np.uint8),
            "mask": np.full((40, 40), 255, dtype=np.uint8),
            "kps": np.array([(10, 20), (30, 20), (20, 15), (12, 32), (28, 32)], dtype=np.float32),
        }
        src_center = np.array([20.0, 20.0], dtype=np.float32)
        dst_kps = (hair["kps"] - src_center) * 2.0 + src_center + np.array([60.0, 50.0], dtype=np.float32)
        out = warp_hair_layer(frame.copy(), hair, dst_kps, 1.0)
        self.assertEqual(out.shape, frame.shape)
        center = out[70, 80]
        self.assertGreater(int(center[2]), 150)
        self.assertLess(int(center[0]), 40)
        self.assertEqual(int(out[2, 2].sum()), 0)
        unchanged = warp_hair_layer(frame.copy(), hair, dst_kps, 0.0)
        self.assertEqual(int(unchanged.sum()), 0)
        self.assertIs(warp_hair_layer(frame, None, dst_kps, 1.0), frame)


class FaceAssetsTest(unittest.TestCase):
    def test_face_model_and_swapper_assets(self):
        self.assertTrue(FACE_LANDMARKER_MODEL.is_file() or FACE_DIR.is_dir())
        if (ROOT / "assets" / "local").is_dir():
            self.assertTrue(HAIR_SEGMENTER_MODEL.is_file())
            self.assertGreater(HAIR_SEGMENTER_MODEL.stat().st_size, 1024)
        if FACE_DIR.is_dir():
            self.assertTrue(any((FACE_DIR / "models").glob("inswapper_128*.onnx")))
            self.assertTrue((ROOT / "assets" / "local" / "face" / "kina_face.png").is_file())


if __name__ == "__main__":
    unittest.main()
