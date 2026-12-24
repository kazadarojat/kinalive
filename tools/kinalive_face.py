"""Tracking wajah cepat + swap async untuk aplikasi Kinalive.

Tracking memakai MediaPipe Face Landmarker (Apache-2.0, ~10 ms/frame di CPU).
Lima titik kunci (dua mata, ujung hidung, dua sudut mulut) dibentuk menjadi
objek target yang kompatibel dengan AsyncLiveSwapper milik FaceLive; model
InSwapper tetap berjalan di DirectML pada thread terpisah.
"""
from __future__ import annotations

import gc
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import cv2
import numpy as np

try:
    from kinalive_stabilize import OneEuroFilter
except ImportError:  # saat diimpor sebagai tools.kinalive_face
    from tools.kinalive_stabilize import OneEuroFilter

ROOT = Path(__file__).resolve().parents[1]
FACE_DIR = ROOT / "facelive"
FACE_MODEL_DIR = ROOT / "assets" / "local" / "models" / "face"
FACE_LANDMARKER_MODEL = FACE_MODEL_DIR / "face_landmarker.task"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
HAIR_SEGMENTER_MODEL = FACE_MODEL_DIR / "hair_segmenter.tflite"
HAIR_SEGMENTER_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "hair_segmenter/float32/latest/hair_segmenter.tflite"
)
DEFAULT_FACE = ROOT / "assets" / "local" / "face" / "kina_face.png"

# Cache embedding wajah sumber agar restart kamera tidak memuat ulang InsightFace.
_SOURCE_CACHE: dict[tuple[str, int, int], Any] = {}
_HAIR_CACHE: dict[tuple[str, int, int], Any] = {}
_SWAPPER_LOCK = threading.Lock()
_SWAPPER_FORCE_CPU = False

# Indeks Face Mesh MediaPipe untuk lima titik alignment ArcFace.
_EYE_A = (33, 133)
_EYE_B = (362, 263)
_EYE_IRIS_A = (468, 469, 470, 471, 472)
_EYE_IRIS_B = (473, 474, 475, 476, 477)
_NOSE = 4
_MOUTH_A = 61
_MOUTH_B = 291
_BROWS_A = (70, 63, 105, 66, 107, 46, 53, 52, 65, 55)
_BROWS_B = (300, 293, 334, 296, 336, 276, 283, 282, 295, 285)
_FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)
_MOUTH_OUTER = (
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
)


def ensure_face_model() -> Path:
    path = FACE_LANDMARKER_MODEL
    if path.is_file() and path.stat().st_size > 1024:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(FACE_LANDMARKER_URL, timeout=60) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(path)
    return path


def ensure_hair_model() -> Path:
    path = HAIR_SEGMENTER_MODEL
    if path.is_file() and path.stat().st_size > 1024:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(HAIR_SEGMENTER_URL, timeout=60) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(path)
    return path


def face_from_mesh(landmarks_px: np.ndarray) -> SimpleNamespace | None:
    """Ubah 478 titik wajah (piksel) menjadi target ber-kps 5 titik."""
    pts = np.asarray(landmarks_px, dtype=np.float32)
    if pts.shape[0] < 300 or pts.shape[1] < 2:
        return None
    if pts.shape[0] >= 478:
        eye_a = pts[list(_EYE_IRIS_A)].mean(axis=0)
        eye_b = pts[list(_EYE_IRIS_B)].mean(axis=0)
    else:
        eye_a = (pts[_EYE_A[0]] + pts[_EYE_A[1]]) * 0.5
        eye_b = (pts[_EYE_B[0]] + pts[_EYE_B[1]]) * 0.5
    nose = pts[_NOSE]
    mouth_a = pts[_MOUTH_A]
    mouth_b = pts[_MOUTH_B]
    kps = np.stack([eye_a, eye_b, nose, mouth_a, mouth_b]).astype(np.float32)
    if float(np.linalg.norm(eye_b - eye_a)) < 4.0:
        return None
    if float(np.linalg.norm(mouth_b - mouth_a)) < 2.0:
        return None
    xs, ys = pts[:, 0], pts[:, 1]
    x1, x2 = float(xs.min()), float(xs.max())
    y1, y2 = float(ys.min()), float(ys.max())
    pad_x = max(4.0, 0.04 * (x2 - x1))
    pad_y = max(4.0, 0.04 * (y2 - y1))
    bbox = np.array([x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y], dtype=np.float32)
    oval = None
    brows = None
    brow_line = None
    mouth = None
    if pts.shape[0] >= 455:
        oval = pts[list(_FACE_OVAL)].copy()
        mouth = pts[list(_MOUTH_OUTER)].copy()
        if pts.shape[0] >= 337:
            brows = np.stack([
                pts[list(_BROWS_A)].mean(axis=0),
                pts[list(_BROWS_B)].mean(axis=0),
            ]).astype(np.float32)
            brow_line = np.concatenate([
                pts[list(_BROWS_A)][::2], pts[list(_BROWS_B)][::2],
            ]).astype(np.float32)
    return SimpleNamespace(bbox=bbox, kps=kps, det_score=1.0, oval=oval,
                           brows=brows, brow_line=brow_line, mouth=mouth)


class FaceTracker:
    """Pembungkus MediaPipe Face Landmarker mode VIDEO (satu wajah)."""

    def __init__(self, model_path: str | Path | None = None,
                 log: Callable[[str], None] | None = None):
        self.log = log or (lambda _m: None)
        self.model_path = Path(model_path) if model_path else ensure_face_model()
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = 0

    def close(self) -> None:
        landmarker = getattr(self, "_landmarker", None)
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def detect(self, frame: np.ndarray, now: float | None = None) -> SimpleNamespace | None:
        if self._landmarker is None:
            return None
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        now = time.monotonic() if now is None else now
        ts = max(int(now * 1000.0), self._last_ts + 1)
        self._last_ts = ts
        result = self._landmarker.detect_for_video(mp_img, ts)
        faces = getattr(result, "face_landmarks", None)
        if not faces:
            return None
        pts = np.array([[p.x * w, p.y * h] for p in faces[0]], dtype=np.float32)
        return face_from_mesh(pts)


class FaceStabilizer:
    """Haluskan landmark wajah 478 titik agar swap dan rambut tidak bergetar.

    Deteksi MediaPipe diperbarui tiap ~33 ms; filter One Euro meredam
    goyangan kecil (kamera/kompresi) saat wajah diam dan tetap mengikuti
    gerakan cepat karena cut-off naik seiring kecepatan.
    """

    def __init__(self):
        self._kps = OneEuroFilter(min_cutoff=1.3, beta=0.012)
        self._bbox = OneEuroFilter(min_cutoff=1.0, beta=0.006)
        self._oval = OneEuroFilter(min_cutoff=1.2, beta=0.010)
        self._brows = OneEuroFilter(min_cutoff=1.2, beta=0.010)
        self._brow_line = OneEuroFilter(min_cutoff=1.2, beta=0.010)
        self._mouth = OneEuroFilter(min_cutoff=1.4, beta=0.014)

    def reset(self) -> None:
        self._kps.reset()
        self._bbox.reset()
        self._oval.reset()
        self._brows.reset()
        self._brow_line.reset()
        self._mouth.reset()

    def update(self, target: Any, now: float | None = None) -> SimpleNamespace | None:
        if target is None:
            return None
        kps_raw = getattr(target, "kps", None)
        bbox_raw = getattr(target, "bbox", None)
        if kps_raw is None or bbox_raw is None:
            return target
        t = time.monotonic() if now is None else float(now)
        kps = self._kps.filter(kps_raw, t)
        bbox = self._bbox.filter(bbox_raw, t)
        oval_raw = getattr(target, "oval", None)
        oval = self._oval.filter(oval_raw, t) if oval_raw is not None else None
        brows_raw = getattr(target, "brows", None)
        brows = self._brows.filter(brows_raw, t) if brows_raw is not None else None
        brow_line_raw = getattr(target, "brow_line", None)
        brow_line = self._brow_line.filter(brow_line_raw, t) if brow_line_raw is not None else None
        mouth_raw = getattr(target, "mouth", None)
        mouth = self._mouth.filter(mouth_raw, t) if mouth_raw is not None else None
        return SimpleNamespace(
            bbox=bbox,
            kps=kps,
            det_score=getattr(target, "det_score", 1.0),
            oval=oval,
            brows=brows,
            brow_line=brow_line,
            mouth=mouth,
        )


class HairSegmenter:
    """Segmentasi rambut MediaPipe (Apache-2.0) untuk lapisan rambut sumber."""

    def __init__(self, model_path: str | Path | None = None):
        self.model_path = Path(model_path) if model_path else ensure_hair_model()
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            output_category_mask=True,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)

    def mask(self, frame: np.ndarray) -> np.ndarray | None:
        if self._segmenter is None:
            return None
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._segmenter.segment(mp_img)
        cat = np.squeeze(result.category_mask.numpy_view())
        return (cat == 1).astype(np.uint8) * 255

    def close(self) -> None:
        segmenter = getattr(self, "_segmenter", None)
        if segmenter is not None:
            try:
                segmenter.close()
            except Exception:
                pass
            self._segmenter = None


def clean_hair_mask(mask: np.ndarray, bbox: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Ambil ponih/rambut depan sumber dengan jendela elips lembut di dahi.

    Masker berupa alpha 0..255 supaya tepi rambut menyatu halus saat ditempel
    ke frame target. Hiasan kepala di atas rambut dan kerah baju di bawah dagu
    tidak ikut terbawa karena berada di luar jendela elips di sekitar dahi.
    """
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    m = np.where(arr > 0, 255, 0).astype(np.uint8)
    if m.size == 0:
        return m
    box = np.asarray(bbox, dtype=np.float32).reshape(-1)
    points = np.asarray(kps, dtype=np.float32)
    if box.size < 4 or points.shape[0] < 2:
        return m
    x1, y1, x2, y2 = box[:4]
    fw = max(1.0, float(x2 - x1))
    fh = max(1.0, float(y2 - y1))
    cx = float(x1 + x2) * 0.5
    eye_y = float(points[0, 1] + points[1, 1]) * 0.5
    h, w = m.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy = eye_y - 0.18 * fh
    rx = 0.52 * fw
    ry = 0.28 * fh
    dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    window = np.clip((1.0 - dist) / 0.35, 0.0, 1.0)
    window = window * window * (3.0 - 2.0 * window)
    bottom = np.clip((eye_y - 0.02 * fh - yy) / max(1.0, 0.04 * fh), 0.0, 1.0)
    weighted = (m.astype(np.float32) * window * bottom).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((weighted > 24).astype(np.uint8), 8)
    if count > 1:
        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float32)
        largest = float(areas.max())
        keep_ids = [
            idx + 1 for idx, area in enumerate(areas)
            if area >= max(90.0, 0.10 * largest)
        ]
        keep = np.isin(labels, keep_ids)
        weighted = np.where(keep, weighted, 0).astype(np.uint8)
    return weighted


def _filter_hair_source_mask(mask: np.ndarray, image: np.ndarray,
                             bbox: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Buang kulit terang dan area mata dari masker rambut sumber.

    Segmenter kadang mengikutkan sedikit kulit dahi atau sudut mata di sela
    poni; bila ikut ditempel, muncul garis terang/pink atau mata ganda.
    """
    m = mask.copy()
    if m.size == 0:
        return m
    lab_l = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 0]
    sel = m > 0
    if int(sel.sum()) > 50:
        vals = lab_l[sel].astype(np.float32)
        med = float(np.median(vals))
        spread = float(np.median(np.abs(vals - med))) * 1.4826
        limit = min(175.0, max(115.0, med + 3.0 * spread))
        m[sel & (lab_l > limit)] = 0
    box = np.asarray(bbox, dtype=np.float32).reshape(-1)
    pts = np.asarray(kps, dtype=np.float32)
    if box.size >= 4 and pts.shape[0] >= 2:
        fw = max(1.0, float(box[2] - box[0]))
        fh = max(1.0, float(box[3] - box[1]))
        h, w = m.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rx = max(4.0, 0.20 * fw)
        ry = max(3.0, 0.16 * fh)
        for ex, ey in pts[:2]:
            zone = ((xx - ex) / rx) ** 2 + ((yy - ey) / ry) ** 2 <= 1.0
            m[zone] = 0
    return m


def prepare_hair_layer(image: np.ndarray, face: Any,
                       log: Callable[[str], None] | None = None) -> dict | None:
    """Ekstrak crop ponih + mask sumber sekali saat foto dimuat."""
    log = log or (lambda _m: None)
    segmenter = None
    try:
        segmenter = HairSegmenter()
        h, w = image.shape[:2]
        scale = min(1.0, 1024.0 / max(h, w))
        if scale < 1.0:
            small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            small = image.copy()
        mask = segmenter.mask(small)
        if mask is None:
            return None
        # Tutup celah kecil di sela helai poni agar tidak membawa warna kulit
        # sumber saat lapisan ditempel ke adegan yang berbeda pencahayaan.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        kps_small = np.asarray(face.kps, dtype=np.float32) * scale
        bbox_small = np.asarray(face.bbox, dtype=np.float32) * scale
        mask = _filter_hair_source_mask(mask, small, bbox_small, kps_small)
        mask = clean_hair_mask(mask, bbox_small, kps_small)
        ys, xs = np.where(mask > 8)
        if xs.size < 40:
            return None
        pad = 8
        sh, sw = mask.shape[:2]
        bx1 = max(0, int(xs.min()) - pad)
        by1 = max(0, int(ys.min()) - pad)
        bx2 = min(sw, int(xs.max()) + pad + 1)
        by2 = min(sh, int(ys.max()) + pad + 1)
        offset = np.array([bx1, by1], dtype=np.float32)
        return {
            "image": small[by1:by2, bx1:bx2].copy(),
            "mask": mask[by1:by2, bx1:bx2].copy(),
            "kps": kps_small - offset,
        }
    except Exception as exc:
        log(f"Ubah rambut tidak tersedia: {exc}")
        return None
    finally:
        if segmenter is not None:
            segmenter.close()


def _target_hair_lab(frame: np.ndarray, bbox: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """Perkiraan statistik warna rambut target dari area atas kepala."""
    if bbox is None or len(bbox) < 4:
        return None
    h, w = frame.shape[:2]
    bx1, by1, bx2, by2 = [float(v) for v in bbox[:4]]
    fw, fh = bx2 - bx1, by2 - by1
    if fw < 8.0 or fh < 8.0:
        return None
    rx1 = max(0, int(bx1 - 0.12 * fw))
    rx2 = min(w, int(bx2 + 0.12 * fw))
    ry1 = max(0, int(by1 - 0.60 * fh))
    ry2 = min(h, int(by1 + 0.03 * fh))
    if rx2 - rx1 < 8 or ry2 - ry1 < 8:
        return None
    roi = frame[ry1:ry2, rx1:rx2]
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    lum = lab[..., 0]
    otsu, _ = cv2.threshold(lum, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Ambil klaster gelap (rambut) dan buang latar terang di sekitarnya.
    limit = float(min(otsu, np.percentile(lum, 60)))
    selected = lum <= limit
    if int(selected.sum()) < 40:
        limit = float(np.percentile(lum, 60))
        selected = lum <= limit
    if int(selected.sum()) < 40:
        selected = np.ones_like(lum, dtype=bool)
    vals = lab[selected].astype(np.float32)
    return vals.mean(axis=0), np.maximum(1.0, vals.std(axis=0))


def _hair_target_stats(frame: np.ndarray, bbox: Any, state: dict | None,
                       state_alpha: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Statistik rambut target dengan EMA; dihitung ulang ~8 Hz agar hemat CPU."""
    if state is None:
        return _target_hair_lab(frame, bbox)
    now = time.monotonic()
    last = state.get("stats_t")
    prev_mean = state.get("dst_mean")
    prev_std = state.get("dst_std")
    has_prev = (prev_mean is not None and prev_std is not None
                and len(prev_mean) == 3 and len(prev_std) == 3)
    raw = None
    if last is None or now - float(last) >= 0.12:
        raw = _target_hair_lab(frame, bbox)
        state["stats_t"] = now
    if raw is not None:
        dst_mean, dst_std = raw
        if has_prev:
            a = max(0.0, min(1.0, float(state_alpha)))
            dst_mean = prev_mean * (1.0 - a) + dst_mean * a
            dst_std = prev_std * (1.0 - a) + dst_std * a
        state["dst_mean"] = np.asarray(dst_mean, dtype=np.float32)
        state["dst_std"] = np.asarray(dst_std, dtype=np.float32)
        return state["dst_mean"], state["dst_std"]
    if has_prev:
        return prev_mean, prev_std
    return None


def _match_hair_lab(warped: np.ndarray, warped_mask: np.ndarray, frame: np.ndarray,
                    bbox: Any, state: dict | None = None,
                    state_alpha: float = 0.18) -> np.ndarray | None:
    stats = _hair_target_stats(frame, bbox, state, state_alpha)
    if stats is None:
        return None
    dst_mean, dst_std = stats
    selected = warped_mask > 180
    if int(selected.sum()) < 40:
        return None
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
    src_vals = lab[selected]
    src_mean = src_vals.mean(axis=0)
    src_std = np.maximum(1.0, src_vals.std(axis=0))
    weights = (0.95, 1.0, 1.0)
    rlim = ((0.45, 1.05), (0.25, 0.95), (0.25, 0.95))
    for ch, weight in enumerate(weights):
        ratio = float(np.clip(dst_std[ch] / src_std[ch], *rlim[ch]))
        matched = (lab[..., ch] - src_mean[ch]) * ratio + dst_mean[ch]
        # Transformasikan seluruh ROI (termasuk piksel kulit di sela poni) supaya
        # tepi blur tidak membawa warna kulit sumber yang terang ke adegan gelap.
        lab[..., ch] = lab[..., ch] * (1.0 - weight) + matched * weight
    hi = float(dst_mean[0] + 1.25 * dst_std[0])
    lab[..., 0] = np.clip(lab[..., 0], 0.0, hi)
    return np.clip(lab, 0.0, 255.0)


def _match_hair_tone(warped: np.ndarray, warped_mask: np.ndarray, frame: np.ndarray,
                     bbox: Any, state: dict | None = None,
                     state_alpha: float = 0.18) -> np.ndarray:
    """Cocokkan terang/warna ponih dengan rambut target agar menyatu dengan adegan.

    Bila ``state`` diberikan, statistik warna target dirata-ratakan antar frame
    supaya ponih tidak berkedip saat kepala bergerak di bawah cahaya berbeda.
    """
    lab = _match_hair_lab(warped, warped_mask, frame, bbox, state=state,
                          state_alpha=state_alpha)
    if lab is None:
        return warped
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def warp_hair_layer(frame: np.ndarray, hair: dict | None, target: Any,
                    strength: float = 1.0, state: dict | None = None) -> np.ndarray:
    """Warnai dan beri tekstur rambut target mengikuti rambut foto sumber.

    Poni sumber tidak ditempel utuh (mudah terlihat seperti wig tipis);
    yang dipindahkan adalah warna LAB, gradasi terang, dan detail helai
    frekuensi tinggi ke piksel rambut gelap target. Kulit, dahi, dan mata
    dibiarkan utuh karena gerbang luminans hanya meloloskan piksel gelap.
    target berupa array 5 titik tetap didukung untuk kompatibilitas.
    """
    if frame is None or not hair or target is None:
        return frame
    strength = max(0.0, min(1.0, float(strength)))
    if strength <= 0.0:
        return frame
    img = hair.get("image")
    mask = hair.get("mask")
    src_kps = np.asarray(hair.get("kps"), dtype=np.float32)
    if img is None or mask is None or src_kps.shape != (5, 2):
        return frame
    legacy = isinstance(target, np.ndarray)
    if legacy:
        dst_kps = np.asarray(target, dtype=np.float32)
    else:
        dst_kps = np.asarray(getattr(target, "kps", None), dtype=np.float32)
    if dst_kps.shape != (5, 2):
        return frame
    matrix, _ = cv2.estimateAffinePartial2D(src_kps, dst_kps, method=cv2.LMEDS)
    if matrix is None or not np.all(np.isfinite(matrix)):
        return frame
    hs, ws = img.shape[:2]
    corners = np.array([[0, 0, 1], [ws, 0, 1], [ws, hs, 1], [0, hs, 1]], dtype=np.float32)
    mapped = corners @ matrix.T
    h, w = frame.shape[:2]
    x1 = max(0, int(np.floor(mapped[:, 0].min())))
    y1 = max(0, int(np.floor(mapped[:, 1].min())))
    x2 = min(w, int(np.ceil(mapped[:, 0].max())) + 1)
    y2 = min(h, int(np.ceil(mapped[:, 1].max())) + 1)
    if x2 <= x1 or y2 <= y1:
        return frame
    local = matrix.copy()
    local[0, 2] -= x1
    local[1, 2] -= y1
    rw, rh = x2 - x1, y2 - y1
    warped = cv2.warpAffine(img, local, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warped_mask = cv2.warpAffine(mask, local, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0)
    if legacy:
        alpha = cv2.GaussianBlur(warped_mask, (5, 5), 0).astype(np.float32) / 255.0
        alpha = np.clip(alpha * 1.04 * strength, 0.0, 1.0)[..., None]
        roi = frame[y1:y2, x1:x2].astype(np.float32)
        blended = warped.astype(np.float32) * alpha + roi * (1.0 - alpha)
        frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
        return frame
    bbox = getattr(target, "bbox", None)
    if bbox is None or len(bbox) < 4:
        return frame
    bx1, by1, bx2, by2 = [float(v) for v in bbox[:4]]
    fh = max(1.0, by2 - by1)
    eye_y = float(dst_kps[0, 1] + dst_kps[1, 1]) * 0.5
    brows_raw = getattr(target, "brows", None)
    brow_y = eye_y - 0.10 * fh
    if brows_raw is not None:
        brows_arr = np.asarray(brows_raw, dtype=np.float32)
        if brows_arr.ndim == 2 and brows_arr.shape[0] >= 1 and brows_arr.shape[1] >= 2:
            brow_y = float(brows_arr[:, 1].min())
    lab_d = _match_hair_lab(warped, warped_mask, frame, bbox, state=state)
    if lab_d is None:
        lab_d = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
    roi = frame[y1:y2, x1:x2]
    lab_r = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    mask_bin = (warped_mask > 40).astype(np.float32)
    if rw >= 64 and rh >= 64:
        sw, sh = max(8, rw // 4), max(8, rh // 4)
        small = cv2.resize(mask_bin, (sw, sh), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 3.0)
        spatial = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)
    else:
        spatial = cv2.GaussianBlur(mask_bin, (0, 0), 12.0)
    spatial = np.clip(spatial * 1.3, 0.0, 1.0)
    lum = lab_r[..., 0]
    shown = lum[spatial > 0.25]
    if shown.size < 40:
        return frame
    limit = float(np.percentile(shown, 76))
    gate = np.clip((limit + 10.0 - lum) / max(12.0, 0.4 * limit + 10.0), 0.0, 1.0)
    gate = gate * gate * (3.0 - 2.0 * gate)
    yy = np.arange(y1, y2, dtype=np.float32)[:, None] + 0.5
    bottom = np.clip((brow_y - 0.005 * fh - yy) / max(1.0, 0.03 * fh), 0.0, 1.0)
    top = np.clip((yy - (y1 + 0.15 * rh)) / max(1.0, 0.35 * rh), 0.0, 1.0)
    wgt = spatial * gate * bottom * top * strength
    high = lab_d[..., 0] - cv2.GaussianBlur(lab_d[..., 0], (0, 0), 3.0)
    out = lab_r.copy()
    out[..., 1] = lab_r[..., 1] * (1.0 - 0.85 * wgt) + lab_d[..., 1] * (0.85 * wgt)
    out[..., 2] = lab_r[..., 2] * (1.0 - 0.85 * wgt) + lab_d[..., 2] * (0.85 * wgt)
    out[..., 0] = (lab_r[..., 0] * (1.0 - 0.58 * wgt) + lab_d[..., 0] * (0.58 * wgt)
                   + 0.70 * high * wgt)
    result = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    active = wgt > 1e-4
    result[~active] = roi[~active]
    frame[y1:y2, x1:x2] = result
    return frame


def _face_oval_roi(shape: tuple[int, ...], target: Any,
                   expand: float = 1.06) -> tuple[np.ndarray, int, int, int, int] | None:
    oval = getattr(target, "oval", None)
    bbox = getattr(target, "bbox", None)
    if oval is None or bbox is None or len(bbox) < 4:
        return None
    pts = np.asarray(oval, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 8 or pts.shape[1] < 2:
        return None
    fw = float(bbox[2] - bbox[0])
    fh = float(bbox[3] - bbox[1])
    if fw < 8.0 or fh < 8.0:
        return None
    h, w = shape[:2]
    center = pts.mean(axis=0)
    expanded = (pts - center) * float(expand) + center
    sigma = float(np.clip(0.035 * max(fw, fh), 1.5, 24.0))
    pad = int(np.ceil(sigma * 3.0)) + 3
    x1 = max(0, int(np.floor(expanded[:, 0].min())) - pad)
    y1 = max(0, int(np.floor(expanded[:, 1].min())) - pad)
    x2 = min(w, int(np.ceil(expanded[:, 0].max())) + pad + 1)
    y2 = min(h, int(np.ceil(expanded[:, 1].max())) + pad + 1)
    if x2 <= x1 or y2 <= y1:
        return None
    local = np.round(expanded - np.array([x1, y1], dtype=np.float32)).astype(np.int32)
    roi_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [local], 255)
    if int(roi_mask.sum()) == 0:
        return None
    # Jangan erode: blur langsung dari polygon membuat tepi 50% tepat di batas wajah
    # sehingga tidak ada cincin kulit asli / garis dagu ganda di sekitar swap.
    roi_alpha = cv2.GaussianBlur(roi_mask, (0, 0), sigma).astype(np.float32) / 255.0
    return np.clip(roi_alpha, 0.0, 1.0), x1, y1, x2, y2


def face_oval_alpha(shape: tuple[int, ...], target: Any,
                    expand: float = 1.06) -> np.ndarray | None:
    """Alpha masker kontur wajah (polygon Face Mesh) dengan tepi lembut."""
    result = _face_oval_roi(shape, target, expand)
    if result is None:
        return None
    roi_alpha, x1, y1, x2, y2 = result
    alpha = np.zeros(shape[:2], dtype=np.float32)
    alpha[y1:y2, x1:x2] = roi_alpha
    return alpha


def composite_face_contour(original: np.ndarray, swapped: np.ndarray,
                           target: Any) -> tuple[np.ndarray, np.ndarray | None]:
    """Batasi hasil swap ke kontur wajah agar tidak ada halo di luar wajah."""
    result = _face_oval_roi(swapped.shape, target)
    if result is None:
        return swapped, None
    roi_alpha, x1, y1, x2, y2 = result
    out = original.copy()
    out[y1:y2, x1:x2] = cv2.blendLinear(
        swapped[y1:y2, x1:x2], original[y1:y2, x1:x2],
        roi_alpha, np.ascontiguousarray(1.0 - roi_alpha),
    )
    alpha = np.zeros(swapped.shape[:2], dtype=np.float32)
    alpha[y1:y2, x1:x2] = roi_alpha
    return out, alpha


def _refine_roi(shape: tuple[int, ...], target: Any) -> tuple[int, int, int, int]:
    bbox = getattr(target, "bbox", None)
    h, w = shape[:2]
    bx1, by1, bx2, by2 = [float(v) for v in bbox[:4]]
    fw, fh = bx2 - bx1, by2 - by1
    oval = getattr(target, "oval", None)
    if oval is not None:
        pts = np.asarray(oval, dtype=np.float32)
        if pts.ndim == 2 and pts.shape[0] >= 8 and pts.shape[1] >= 2:
            center = pts.mean(axis=0)
            expanded = (pts - center) * 1.06 + center
            sigma = float(np.clip(0.035 * max(fw, fh), 1.5, 24.0))
            pad = int(np.ceil(sigma * 3.0)) + 3
            x1 = max(0, int(np.floor(expanded[:, 0].min())) - pad)
            y1 = max(0, int(np.floor(expanded[:, 1].min())) - pad)
            x2 = min(w, int(np.ceil(expanded[:, 0].max())) + pad + 1)
            y2 = min(h, int(np.ceil(expanded[:, 1].max())) + pad + 1)
            return x1, y1, x2, y2
    x1 = max(0, int(bx1 - 0.15 * fw))
    y1 = max(0, int(by1 - 0.10 * fh))
    x2 = min(w, int(bx2 + 0.15 * fw))
    y2 = min(h, int(by2 + 0.20 * fh))
    return x1, y1, x2, y2


def refine_face_swap(original: np.ndarray, swapped: np.ndarray, target: Any,
                     face_alpha: np.ndarray | None = None,
                     state: dict | None = None,
                     state_alpha: float = 0.22) -> np.ndarray:
    """Selaraskan tone kulit, tekstur, dan ketajaman hasil swap di area wajah.

    ``state`` menyimpan statistik warna antar frame (EMA) agar koreksi tone
    tidak berkedip ketika statistik ROI berubah sedikit demi sedikit.
    """
    if original is None or swapped is None or original.shape != swapped.shape:
        return swapped
    bbox = getattr(target, "bbox", None)
    if bbox is None or len(bbox) < 4:
        return swapped
    x1, y1, x2, y2 = _refine_roi(swapped.shape, target)
    if x2 - x1 < 12 or y2 - y1 < 12:
        return swapped
    orig_roi = original[y1:y2, x1:x2]
    swap_roi = swapped[y1:y2, x1:x2]
    roi_alpha = None
    if face_alpha is not None and face_alpha.shape[:2] == swapped.shape[:2]:
        roi_alpha = np.ascontiguousarray(face_alpha[y1:y2, x1:x2])
        region = roi_alpha > 0.5
    else:
        diff = np.abs(swap_roi.astype(np.int16) - orig_roi.astype(np.int16)).sum(axis=2)
        region = diff > 10
    if int(region.sum()) < 80:
        return swapped

    lab_swap = cv2.cvtColor(swap_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_orig = cv2.cvtColor(orig_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Haluskan grain hasil swap sebelum pencocokan tone supaya kulit tidak berbintik.
    smooth_l = cv2.bilateralFilter(lab_swap[..., 0], 5, 16, 4).astype(np.float32)
    lab_swap[..., 0] = lab_swap[..., 0] * 0.35 + smooth_l * 0.65
    weights = (0.55, 0.65, 0.65)
    src_means, dst_means, src_stds, dst_stds = [], [], [], []
    for ch in range(3):
        src_vals = lab_swap[..., ch][region]
        dst_vals = lab_orig[..., ch][region]
        src_means.append(float(src_vals.mean()))
        dst_means.append(float(dst_vals.mean()))
        src_stds.append(max(1.0, float(src_vals.std())))
        dst_stds.append(max(1.0, float(dst_vals.std())))
    if state is not None:
        cur = {
            "src_mean": np.asarray(src_means, dtype=np.float32),
            "dst_mean": np.asarray(dst_means, dtype=np.float32),
            "src_std": np.asarray(src_stds, dtype=np.float32),
            "dst_std": np.asarray(dst_stds, dtype=np.float32),
        }
        a = max(0.0, min(1.0, float(state_alpha)))
        for key, value in cur.items():
            prev = state.get(key)
            if prev is not None and getattr(prev, "shape", None) == value.shape:
                cur[key] = prev * (1.0 - a) + value * a
            state[key] = cur[key]
        src_means = [float(v) for v in cur["src_mean"]]
        dst_means = [float(v) for v in cur["dst_mean"]]
        src_stds = [float(v) for v in cur["src_std"]]
        dst_stds = [float(v) for v in cur["dst_std"]]
    for ch, weight in enumerate(weights):
        ratio = float(np.clip(dst_stds[ch] / src_stds[ch], 0.82, 1.18))
        ratio = 1.0 + weight * (ratio - 1.0)
        matched = (lab_swap[..., ch] - src_means[ch]) * ratio + dst_means[ch]
        lab_swap[..., ch] = lab_swap[..., ch] * (1.0 - weight) + matched * weight
    colored = cv2.cvtColor(np.clip(lab_swap, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    blur = cv2.GaussianBlur(colored, (0, 0), 1.0)
    sharp = cv2.addWeighted(colored.astype(np.float32), 1.38,
                            blur.astype(np.float32), -0.38, 0.0)
    sharp_u8 = np.clip(sharp, 0, 255).astype(np.uint8)
    # Tanpa mencampur grain asli: bising kamera gelap membuat wajah hasil swap keruh.
    if roi_alpha is not None:
        soft = roi_alpha
    else:
        soft = np.clip(cv2.GaussianBlur(region.astype(np.float32), (0, 0), 2.5) * 1.6,
                       0.0, 1.0).astype(np.float32)
    swapped[y1:y2, x1:x2] = cv2.blendLinear(
        sharp_u8, swap_roi, soft, np.ascontiguousarray(1.0 - soft))
    return swapped


def _mouth_roi(shape: tuple[int, ...], target: Any,
               strength: float = 1.0) -> tuple[np.ndarray, int, int, int, int] | None:
    mouth = getattr(target, "mouth", None)
    if mouth is None:
        return None
    pts = np.asarray(mouth, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 6 or pts.shape[1] < 2:
        return None
    if not np.all(np.isfinite(pts)):
        return None
    s = max(0.0, min(1.0, float(strength)))
    if s <= 0.0:
        return None
    center = pts.mean(axis=0)
    expand = 1.06 + 0.16 * s
    expanded = (pts - center) * expand + center
    width = float(expanded[:, 0].max() - expanded[:, 0].min())
    height = float(expanded[:, 1].max() - expanded[:, 1].min())
    if width < 4.0 or height < 2.0:
        return None
    sigma = float(np.clip(0.06 * width, 1.2, 8.0))
    pad = int(np.ceil(sigma * 3.0)) + 2
    h, w = shape[:2]
    x1 = max(0, int(np.floor(expanded[:, 0].min())) - pad)
    y1 = max(0, int(np.floor(expanded[:, 1].min())) - pad)
    x2 = min(w, int(np.ceil(expanded[:, 0].max())) + pad + 1)
    y2 = min(h, int(np.ceil(expanded[:, 1].max())) + pad + 1)
    if x2 <= x1 or y2 <= y1:
        return None
    local = np.round(expanded - np.array([x1, y1], dtype=np.float32)).astype(np.int32)
    roi_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [local], 255)
    if int(roi_mask.sum()) == 0:
        return None
    roi_alpha = cv2.GaussianBlur(roi_mask, (0, 0), sigma).astype(np.float32) / 255.0
    roi_alpha = np.clip(roi_alpha * s, 0.0, 1.0)
    return roi_alpha, x1, y1, x2, y2


def mouth_alpha(shape: tuple[int, ...], target: Any,
                strength: float = 1.0) -> np.ndarray | None:
    """Alpha area bibir asli (polygon 20 titik MediaPipe) dengan tepi lembut."""
    result = _mouth_roi(shape, target, strength)
    if result is None:
        return None
    roi_alpha, x1, y1, x2, y2 = result
    alpha = np.zeros(shape[:2], dtype=np.float32)
    alpha[y1:y2, x1:x2] = roi_alpha
    return alpha


def preserve_mouth(original: np.ndarray, swapped: np.ndarray, target: Any,
                   strength: float = 1.0) -> np.ndarray:
    """Kembalikan bibir/mulut asli di atas hasil swap agar gerak bicara tetap alami."""
    if original is None or swapped is None or original.shape != swapped.shape:
        return swapped
    result = _mouth_roi(swapped.shape, target, strength)
    if result is None:
        return swapped
    alpha, x1, y1, x2, y2 = result
    if float(alpha.max()) <= 0.01:
        return swapped
    out = swapped.copy()
    out[y1:y2, x1:x2] = cv2.blendLinear(
        original[y1:y2, x1:x2], swapped[y1:y2, x1:x2],
        alpha, np.ascontiguousarray(1.0 - alpha),
    )
    return out


def _forehead_swap_target(target: Any) -> Any:
    """Lengkapi target dengan landmark_2d_68 (baris 17-26) dari garis alis asli."""
    brow_line = getattr(target, "brow_line", None)
    brows = getattr(target, "brows", None)
    pts = brow_line if brow_line is not None else brows
    if pts is None:
        return target
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
        return target
    landmark = np.zeros((27, 2), dtype=np.float32)
    take = min(10, arr.shape[0])
    if take >= 10:
        landmark[17:27] = arr[:10]
    else:
        reps = np.repeat(arr, int(np.ceil(10.0 / take)), axis=0)[:10]
        landmark[17:27] = reps
    data = dict(getattr(target, "__dict__", {}))
    if not data:
        return target
    data["landmark_2d_68"] = landmark
    return SimpleNamespace(**data)


class FaceSwapEngine:
    """Akses FaceLive (InsightFace + InSwapper) tanpa membuka UI FaceLive."""

    def __init__(self, log: Callable[[str], None] | None = None):
        self.log = log or (lambda _m: None)
        self._prepared = False
        self._swapper: Any = None
        self._source: Any = None
        self._source_path: str | None = None
        self._hair: dict | None = None
        self._last_swap_applied = False
        self._refine_state: dict = {}
        self._hair_state: dict = {}

    def prepare_environment(self) -> None:
        if self._prepared:
            return
        if not FACE_DIR.is_dir():
            raise RuntimeError(f"Folder FaceLive tidak ditemukan: {FACE_DIR}")
        os.environ["PATH"] = str(FACE_DIR) + os.pathsep + os.environ.get("PATH", "")
        if str(FACE_DIR) not in sys.path:
            sys.path.insert(0, str(FACE_DIR))
        import onnxruntime as ort
        import modules.globals as g

        providers = ort.get_available_providers()
        self._use_dml = "DmlExecutionProvider" in providers and not _SWAPPER_FORCE_CPU
        g.execution_providers = ["DmlExecutionProvider"] if self._use_dml else ["CPUExecutionProvider"]
        g.det_size = 320
        g.mouth_mask = False
        g.poisson_blend = False
        g.map_faces = False
        g.many_faces = False
        g.opacity = 1.0
        g.forehead_height = 1.0
        g.nsfw_filter = False
        g.live_async_swap = True
        g.frame_processors = ["face_swapper"]
        g.fp_ui = {"face_enhancer": False, "face_enhancer_gpen256": False, "face_enhancer_gpen512": False}
        self._prepared = True
        if self._use_dml:
            self.log("Face swap memakai DirectML (GPU).")
        else:
            self.log("Face swap memakai CPU.")
            if _SWAPPER_FORCE_CPU:
                self.log("Catatan: GPU/DirectML sempat gagal; face swap berjalan di CPU (lebih lambat).")

    def load_source(self, path: str) -> Any:
        self.prepare_environment()
        if not path:
            self._source = None
            self._source_path = None
            self._hair = None
            self._refine_state.clear()
            self._hair_state.clear()
            return None
        source_path = Path(path).resolve()
        if not source_path.is_file():
            raise RuntimeError(f"Foto wajah tidak ditemukan: {path}")
        stat = source_path.stat()
        cache_key = (str(source_path), int(stat.st_mtime), int(stat.st_size))
        if self._source_path != str(source_path):
            self._refine_state.clear()
            self._hair_state.clear()
        cached = _SOURCE_CACHE.get(cache_key)
        if cached is not None:
            self._source = cached
            self._source_path = str(source_path)
            self._hair = _HAIR_CACHE.get(cache_key)
            return cached
        from modules import imread_unicode
        from modules.face_analyser import get_one_face

        img = imread_unicode(str(source_path))
        if img is None:
            raise RuntimeError(f"Gagal membaca foto wajah: {path}")
        face = get_one_face(img)
        if face is None:
            raise RuntimeError(f"Tidak ada wajah terdeteksi di {source_path.name}")
        hair = prepare_hair_layer(img, face, log=self.log)
        if len(_SOURCE_CACHE) >= 8:
            _SOURCE_CACHE.clear()
            _HAIR_CACHE.clear()
        _SOURCE_CACHE[cache_key] = face
        _HAIR_CACHE[cache_key] = hair
        self._source = face
        self._source_path = str(source_path)
        self._hair = hair
        return face

    def ensure_swapper(self) -> None:
        global _SWAPPER_FORCE_CPU
        self.prepare_environment()
        if self._swapper is not None:
            return
        from modules import globals as g
        from modules.processors.frame import face_swapper as fs

        with _SWAPPER_LOCK:
            if _SWAPPER_FORCE_CPU:
                g.execution_providers = ["CPUExecutionProvider"]
                self._use_dml = False
            swapper = fs.get_face_swapper()
            if swapper is None and self._use_dml:
                reason = str(getattr(fs, "LAST_SWAPPER_ERROR", "") or "").strip()
                self.log(
                    "Face swap DirectML gagal memuat model"
                    + (f" ({reason})" if reason else "")
                    + "; beralih ke CPU (lebih lambat)."
                )
                _SWAPPER_FORCE_CPU = True
                self._use_dml = False
                g.execution_providers = ["CPUExecutionProvider"]
                gc.collect()
                swapper = fs.get_face_swapper()
                if swapper is not None:
                    self.log(
                        "Face swap berjalan di CPU. Tutup aplikasi GPU lain lalu mulai ulang kamera "
                        "agar kembali memakai DirectML."
                    )
            if swapper is None:
                _SWAPPER_FORCE_CPU = True
                raise RuntimeError(
                    "Model face swapper gagal dimuat di GPU maupun CPU. "
                    "Pastikan facelive/models/inswapper_128_fp16.onnx tidak rusak."
                )
            self._swapper = fs.AsyncLiveSwapper()

    def swap(self, target: Any, frame: np.ndarray,
             hair: bool = False, hair_strength: float = 1.0,
             mouth: float = 0.0, forehead: float = 1.0,
             opacity: float = 1.0) -> np.ndarray:
        self._last_swap_applied = False
        if self._source is None or target is None:
            return frame
        mouth = max(0.0, min(1.0, float(mouth)))
        forehead = max(0.0, min(1.0, float(forehead)))
        opacity = max(0.0, min(1.0, float(opacity)))
        if self._swapper is not None:
            original = frame.copy()
            try:
                from modules import globals as g
                g.forehead_height = forehead
                g.opacity = opacity
            except Exception:
                pass
            swapper_target = target if forehead >= 0.999 else _forehead_swap_target(target)
            frame = self._swapper.swap(self._source, swapper_target, frame)
            if not np.array_equal(frame, original):
                self._last_swap_applied = True
                composite, alpha = composite_face_contour(original, frame, target)
                frame = refine_face_swap(original, composite, target, alpha,
                                         state=self._refine_state)
                if mouth > 0.0:
                    frame = preserve_mouth(original, frame, target, mouth)
            else:
                # Swap async belum siap: jangan tempel rambut di atas wajah lama.
                frame = original
        if hair and self._last_swap_applied and self._hair is not None:
            frame = warp_hair_layer(frame, self._hair, target, hair_strength,
                                    state=self._hair_state)
        return frame

    @property
    def last_swap_applied(self) -> bool:
        return self._last_swap_applied

    def model_loaded(self) -> bool:
        if self._swapper is None or not self._prepared:
            return False
        try:
            from modules.processors.frame import face_swapper as fs
            return fs.FACE_SWAPPER is not None
        except Exception:
            return False

    def clear(self) -> None:
        if self._swapper is not None:
            self._swapper.clear()

    def close(self) -> None:
        swapper, self._swapper = self._swapper, None
        if swapper is not None:
            try:
                swapper.close()
            except Exception:
                pass

    @property
    def source_path(self) -> str | None:
        return self._source_path
