"""Tes helper face tracking dan ketersediaan model/model swap."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import kinalive_face as kf  # noqa: E402
from kinalive_face import (  # noqa: E402
    FACE_DIR, FACE_LANDMARKER_MODEL, HAIR_SEGMENTER_MODEL,
    FaceSwapEngine, _BROWS_A, _BROWS_B, _EYE_A, _EYE_B, _EYE_IRIS_A, _EYE_IRIS_B,
    _FACE_OVAL, _MOUTH_A, _MOUTH_B, _NOSE, _filter_hair_source_mask,
    _match_hair_tone, clean_hair_mask, composite_face_contour, face_from_mesh,
    face_oval_alpha, refine_face_swap, warp_hair_layer,
)


def _oval_points(cx, cy, rx, ry, count=36):
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return np.stack([cx + rx * np.cos(angles), cy + ry * np.sin(angles)], axis=1).astype(np.float32)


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
        pts[list(_BROWS_A)] = np.array([[100, 85], [115, 82], [130, 84], [140, 88], [110, 86],
                                        [125, 83], [135, 85], [145, 89], [108, 87], [122, 84]])
        pts[list(_BROWS_B)] = np.array([[190, 85], [205, 82], [220, 84], [230, 88], [200, 86],
                                        [215, 83], [225, 85], [235, 89], [198, 87], [212, 84]])
        target = face_from_mesh(pts)
        self.assertIsNotNone(target)
        np.testing.assert_allclose(target.kps[0], (110, 100))
        np.testing.assert_allclose(target.kps[1], (210, 100))
        np.testing.assert_allclose(target.kps[2], (160, 150))
        self.assertEqual(target.oval.shape, (len(_FACE_OVAL), 2))
        np.testing.assert_allclose(target.oval[0], pts[_FACE_OVAL[0]])
        np.testing.assert_allclose(target.oval[-1], pts[_FACE_OVAL[-1]])
        self.assertEqual(target.brows.shape, (2, 2))
        np.testing.assert_allclose(target.brows[0], pts[list(_BROWS_A)].mean(axis=0))
        np.testing.assert_allclose(target.brows[1], pts[list(_BROWS_B)].mean(axis=0))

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


class FaceContourTest(unittest.TestCase):
    def _target(self):
        kps = np.array([(45, 55), (75, 55), (60, 70), (48, 85), (72, 85)], dtype=np.float32)
        return SimpleNamespace(
            bbox=np.array([30, 22, 90, 100], dtype=np.float32),
            kps=kps,
            oval=_oval_points(60, 60, 30, 38),
        )

    def test_face_oval_alpha_soft_and_bounded(self):
        target = self._target()
        alpha = face_oval_alpha((120, 120), target)
        self.assertIsNotNone(alpha)
        self.assertEqual(alpha.shape, (120, 120))
        self.assertGreater(float(alpha[60, 60]), 0.95)
        self.assertEqual(float(alpha[2, 2]), 0.0)
        edge = alpha[18:34, 60]
        self.assertTrue(np.any((edge > 0.02) & (edge < 0.95)))
        # Tepi asli kontur tetap tertutup (tanpa erode yang menyisakan cincin kulit).
        self.assertGreater(float(alpha[60, 30]), 0.55)
        self.assertIsNone(face_oval_alpha((120, 120), SimpleNamespace(bbox=target.bbox, oval=None)))

    def test_composite_face_contour_keeps_outside_original(self):
        target = self._target()
        original = np.full((120, 120, 3), (0, 180, 0), dtype=np.uint8)
        swapped = np.full((120, 120, 3), (0, 0, 220), dtype=np.uint8)
        out, alpha = composite_face_contour(original, swapped, target)
        self.assertIsNotNone(alpha)
        np.testing.assert_array_equal(out[60, 60], swapped[60, 60])
        np.testing.assert_array_equal(out[2, 2], original[2, 2])

    def test_refine_face_swap_moves_tone_toward_original(self):
        target = self._target()
        original = np.full((120, 120, 3), (90, 110, 150), dtype=np.uint8)
        swapped = np.full((120, 120, 3), (200, 210, 230), dtype=np.uint8)
        _, alpha = composite_face_contour(original, swapped.copy(), target)
        out = refine_face_swap(original.copy(), swapped.copy(), target, alpha)
        luma = lambda img: float(img[60, 60, 0] * 0.114 + img[60, 60, 1] * 0.587 + img[60, 60, 2] * 0.299)
        orig_l, swap_l, out_l = luma(original), luma(swapped), luma(out)
        self.assertLess(abs(out_l - orig_l), 0.5 * abs(swap_l - orig_l))


class HairToneTest(unittest.TestCase):
    def test_filter_hair_source_mask_removes_skin_and_eyes(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:50] = (30, 25, 25)
        img[50:] = (220, 200, 190)
        mask = np.full((100, 100), 255, dtype=np.uint8)
        bbox = np.array([20, 30, 80, 95], dtype=np.float32)
        kps = np.array([(35, 70), (65, 70), (50, 80), (40, 90), (60, 90)], dtype=np.float32)
        filtered = _filter_hair_source_mask(mask, img, bbox, kps)
        self.assertEqual(int(filtered[10, 50]), 255)
        self.assertEqual(int(filtered[80, 50]), 0)
        self.assertEqual(int(filtered[70, 35]), 0)

    def test_match_hair_tone_darkens_and_neutralizes(self):
        frame = np.full((140, 120, 3), (16, 15, 14), dtype=np.uint8)
        bbox = np.array([30, 50, 90, 120], dtype=np.float32)
        warped = np.full((40, 40, 3), (60, 50, 180), dtype=np.uint8)
        mask = np.full((40, 40), 255, dtype=np.uint8)
        matched = _match_hair_tone(warped, mask, frame, bbox)
        import cv2
        before = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)[..., 0].mean()
        after = cv2.cvtColor(matched, cv2.COLOR_BGR2LAB).astype(np.float32)[..., 0].mean()
        self.assertLess(after, before * 0.5)

    def test_warp_hair_layer_tints_target_hair_and_preserves_skin(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, ::3] = (15, 10, 120)
        img[:, 1::3] = (45, 35, 220)
        img[:, 2::3] = (30, 25, 170)
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[15:] = 255
        hair = {
            "image": img, "mask": mask,
            "kps": np.array([(30, 45), (70, 45), (50, 58), (32, 78), (68, 78)], dtype=np.float32),
        }
        frame = np.full((360, 360, 3), (190, 200, 220), dtype=np.uint8)
        frame[:240] = (40, 35, 65)
        frame[110:160, 100:260] = (90, 110, 185)  # poni terang berbeda dari rambut dasar
        dst_kps = np.array([(130, 170), (230, 170), (180, 202), (134, 232), (226, 232)], dtype=np.float32)
        target = SimpleNamespace(
            kps=dst_kps,
            bbox=np.array([100, 110, 260, 310], dtype=np.float32),
            oval=None,
            brows=np.array([(130, 150), (230, 150)], dtype=np.float32),
        )
        out = warp_hair_layer(frame.copy(), hair, target, 1.0)
        self.assertEqual(out.shape, frame.shape)
        # Poni di atas alis disesuaikan ke warna rambut target.
        self.assertGreater(int(np.abs(out[135, 180].astype(int) - frame[135, 180].astype(int)).sum()), 10)
        # Di bawah garis alis dan kulit tidak tersentuh sama sekali.
        np.testing.assert_array_equal(out[152:240, 110:250], frame[152:240, 110:250])
        np.testing.assert_array_equal(out[240:], frame[240:])
        unchanged = warp_hair_layer(frame.copy(), hair, target, 0.0)
        np.testing.assert_array_equal(unchanged, frame)
        self.assertIs(warp_hair_layer(frame, None, target, 1.0), frame)


class SwapEngineGatingTest(unittest.TestCase):
    class _FakeSwapper:
        def __init__(self, apply: bool):
            self.apply = apply

        def swap(self, source, target, frame):
            if self.apply:
                frame[165:240, 110:250] = (180, 175, 170)
            return frame

    @staticmethod
    def _frame():
        frame = np.zeros((360, 360, 3), dtype=np.uint8)
        frame[:240] = (40, 35, 65)
        frame[110:160, 100:260] = (90, 110, 185)
        frame[240:] = (190, 200, 220)
        return frame

    def _setup(self, apply: bool):
        engine = FaceSwapEngine()
        engine._source = object()
        engine._swapper = self._FakeSwapper(apply)
        engine._hair = {
            "image": np.full((100, 100, 3), (0, 0, 255), dtype=np.uint8),
            "mask": np.full((100, 100), 255, dtype=np.uint8),
            "kps": np.array([(30, 45), (70, 45), (50, 58), (32, 78), (68, 78)], dtype=np.float32),
        }
        target = SimpleNamespace(
            kps=np.array([(130, 170), (230, 170), (180, 202), (134, 232), (226, 232)], dtype=np.float32),
            bbox=np.array([100, 110, 260, 310], dtype=np.float32),
            oval=None,
            brows=np.array([(130, 150), (230, 150)], dtype=np.float32),
        )
        return engine, target

    def test_pending_swap_does_not_paste_hair(self):
        engine, target = self._setup(apply=False)
        frame = self._frame()
        out = engine.swap(target, frame.copy(), hair=True)
        self.assertFalse(engine.last_swap_applied)
        np.testing.assert_array_equal(out, frame)

    def test_applied_swap_tints_hair_only_when_enabled(self):
        engine, target = self._setup(apply=True)
        frame = self._frame()
        without_hair = engine.swap(target, frame.copy(), hair=False)
        self.assertTrue(engine.last_swap_applied)
        with_hair = engine.swap(target, frame.copy(), hair=True)
        # Poni di atas alis berubah saat hair=True, bukan saat hair=False.
        np.testing.assert_array_equal(without_hair[135, 180], frame[135, 180])
        self.assertGreater(int(np.abs(with_hair[135, 180].astype(int) - frame[135, 180].astype(int)).sum()), 10)
        # Area wajah di bawah alis tetap sama seperti tanpa ubah rambut.
        np.testing.assert_array_equal(with_hair[200, 180], without_hair[200, 180])


class SwapperLoadFallbackTest(unittest.TestCase):
    @staticmethod
    def _modules(results, error="bad allocation"):
        calls = []
        fake_fs = ModuleType("modules.processors.frame.face_swapper")
        fake_fs.LAST_SWAPPER_ERROR = error

        class _FakeAsync:
            def close(self):
                pass

        fake_globals = ModuleType("modules.globals")
        fake_globals.execution_providers = ["DmlExecutionProvider"]

        def get_face_swapper():
            calls.append(list(fake_globals.execution_providers))
            return results[len(calls) - 1]

        fake_fs.get_face_swapper = get_face_swapper
        fake_fs.AsyncLiveSwapper = _FakeAsync
        fake_modules = ModuleType("modules")
        fake_modules.globals = fake_globals
        fake_frame = ModuleType("modules.processors.frame")
        fake_frame.face_swapper = fake_fs
        fake_processors = ModuleType("modules.processors")
        fake_processors.frame = fake_frame
        fake_modules.processors = fake_processors
        mods = {
            "modules": fake_modules,
            "modules.globals": fake_globals,
            "modules.processors": fake_processors,
            "modules.processors.frame": fake_frame,
            "modules.processors.frame.face_swapper": fake_fs,
        }
        return mods, calls, fake_globals

    def _engine(self, logs):
        engine = FaceSwapEngine(log=logs.append)
        engine._prepared = True
        engine._use_dml = True
        return engine

    def test_directml_load_failure_falls_back_to_cpu(self):
        old_force = kf._SWAPPER_FORCE_CPU
        kf._SWAPPER_FORCE_CPU = False
        logs: list[str] = []
        mods, calls, fake_globals = self._modules([None, object()])
        engine = self._engine(logs)
        try:
            with mock.patch.dict(sys.modules, mods):
                engine.ensure_swapper()
        finally:
            kf._SWAPPER_FORCE_CPU = old_force
        self.assertEqual(calls, [["DmlExecutionProvider"], ["CPUExecutionProvider"]])
        self.assertFalse(engine._use_dml)
        self.assertEqual(fake_globals.execution_providers, ["CPUExecutionProvider"])
        self.assertIsNotNone(engine._swapper)
        self.assertTrue(any("DirectML gagal memuat model" in line and "bad allocation" in line
                            for line in logs))
        self.assertTrue(any("berjalan di CPU" in line for line in logs))

    def test_directml_and_cpu_failure_raises_clear_error(self):
        old_force = kf._SWAPPER_FORCE_CPU
        kf._SWAPPER_FORCE_CPU = False
        logs: list[str] = []
        mods, calls, _ = self._modules([None, None])
        engine = self._engine(logs)
        try:
            with mock.patch.dict(sys.modules, mods):
                with self.assertRaises(RuntimeError) as ctx:
                    engine.ensure_swapper()
        finally:
            kf._SWAPPER_FORCE_CPU = old_force
        self.assertEqual(len(calls), 2)
        self.assertIsNone(engine._swapper)
        self.assertIn("gagal dimuat di GPU maupun CPU", str(ctx.exception))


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
