"""Tracking wajah cepat + swap async untuk aplikasi Kinalive.

Tracking memakai MediaPipe Face Landmarker (Apache-2.0, ~10 ms/frame di CPU).
Lima titik kunci (dua mata, ujung hidung, dua sudut mulut) dibentuk menjadi
objek target yang kompatibel dengan AsyncLiveSwapper milik FaceLive; model
InSwapper tetap berjalan di DirectML pada thread terpisah.
"""
from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import cv2
import numpy as np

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

# Indeks Face Mesh MediaPipe untuk lima titik alignment ArcFace.
_EYE_A = (33, 133)
_EYE_B = (362, 263)
_EYE_IRIS_A = (468, 469, 470, 471, 472)
_EYE_IRIS_B = (473, 474, 475, 476, 477)
_NOSE = 4
_MOUTH_A = 61
_MOUTH_B = 291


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
    return SimpleNamespace(bbox=bbox, kps=kps, det_score=1.0)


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
    cy = eye_y - 0.06 * fh
    rx = 0.70 * fw
    ry = 0.46 * fh
    dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    window = np.clip((1.0 - dist) / 0.40, 0.0, 1.0)
    window = window * window * (3.0 - 2.0 * window)
    weighted = (m.astype(np.float32) * window).astype(np.uint8)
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
        kps_small = np.asarray(face.kps, dtype=np.float32) * scale
        bbox_small = np.asarray(face.bbox, dtype=np.float32) * scale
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


def warp_hair_layer(frame: np.ndarray, hair: dict | None, target_kps: np.ndarray | None,
                    strength: float = 1.0) -> np.ndarray:
    """Tempelkan rambut/poni sumber ke frame target mengikuti 5 titik wajah."""
    if frame is None or not hair or target_kps is None:
        return frame
    strength = max(0.0, min(1.0, float(strength)))
    if strength <= 0.0:
        return frame
    src_kps = np.asarray(hair.get("kps"), dtype=np.float32)
    dst_kps = np.asarray(target_kps, dtype=np.float32)
    if src_kps.shape != (5, 2) or dst_kps.shape != (5, 2):
        return frame
    matrix, _ = cv2.estimateAffinePartial2D(src_kps, dst_kps, method=cv2.LMEDS)
    if matrix is None or not np.all(np.isfinite(matrix)):
        return frame
    img = hair["image"]
    mask = hair["mask"]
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
    alpha = cv2.GaussianBlur(warped_mask, (7, 7), 0).astype(np.float32) / 255.0
    alpha = np.clip(alpha * 1.05 * strength, 0.0, 1.0)[..., None]
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    blended = warped.astype(np.float32) * alpha + roi * (1.0 - alpha)
    frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame


def refine_face_swap(original: np.ndarray, swapped: np.ndarray, target: Any) -> np.ndarray:
    """Selaraskan tone kulit dan pertajam hasil swap halus di area wajah."""
    if original is None or swapped is None or original.shape != swapped.shape:
        return swapped
    bbox = getattr(target, "bbox", None)
    if bbox is None or len(bbox) < 4:
        return swapped
    h, w = swapped.shape[:2]
    bx1, by1, bx2, by2 = [float(v) for v in bbox[:4]]
    fw, fh = bx2 - bx1, by2 - by1
    x1 = max(0, int(bx1 - 0.18 * fw))
    y1 = max(0, int(by1 - 0.12 * fh))
    x2 = min(w, int(bx2 + 0.18 * fw))
    y2 = min(h, int(by2 + 0.22 * fh))
    if x2 - x1 < 12 or y2 - y1 < 12:
        return swapped
    orig_roi = original[y1:y2, x1:x2]
    swap_roi = swapped[y1:y2, x1:x2]
    diff = np.abs(swap_roi.astype(np.int16) - orig_roi.astype(np.int16)).sum(axis=2)
    changed = diff > 10
    if int(changed.sum()) < 150:
        return swapped

    lab_swap = cv2.cvtColor(swap_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_orig = cv2.cvtColor(orig_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    weights = (0.50, 0.28, 0.28)
    for ch, weight in enumerate(weights):
        src_vals = lab_swap[..., ch][changed]
        dst_vals = lab_orig[..., ch][changed]
        src_mean = float(src_vals.mean())
        dst_mean = float(dst_vals.mean())
        src_std = max(1.0, float(src_vals.std()))
        dst_std = max(1.0, float(dst_vals.std()))
        ratio = 1.0 + weight * (dst_std / src_std - 1.0)
        matched = (lab_swap[..., ch] - src_mean) * ratio + dst_mean
        lab_swap[..., ch] = lab_swap[..., ch] * (1.0 - weight) + matched * weight
    colored = cv2.cvtColor(np.clip(lab_swap, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    blur = cv2.GaussianBlur(colored, (0, 0), 1.0)
    sharp = np.clip(
        colored.astype(np.float32) + 0.35 * (colored.astype(np.float32) - blur.astype(np.float32)),
        0, 255,
    )
    soft = cv2.GaussianBlur(changed.astype(np.float32), (0, 0), 2.5)
    soft = np.clip(soft * 1.6, 0.0, 1.0)[..., None]
    final = sharp * soft + swap_roi.astype(np.float32) * (1.0 - soft)
    swapped[y1:y2, x1:x2] = np.clip(final, 0, 255).astype(np.uint8)
    return swapped


class FaceSwapEngine:
    """Akses FaceLive (InsightFace + InSwapper) tanpa membuka UI FaceLive."""

    def __init__(self, log: Callable[[str], None] | None = None):
        self.log = log or (lambda _m: None)
        self._prepared = False
        self._swapper: Any = None
        self._source: Any = None
        self._source_path: str | None = None
        self._hair: dict | None = None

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
        self._use_dml = "DmlExecutionProvider" in providers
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
        self.log(f"Face swap memakai {'DirectML (GPU)' if self._use_dml else 'CPU'}.")

    def load_source(self, path: str) -> Any:
        self.prepare_environment()
        if not path:
            self._source = None
            self._source_path = None
            self._hair = None
            return None
        source_path = Path(path).resolve()
        if not source_path.is_file():
            raise RuntimeError(f"Foto wajah tidak ditemukan: {path}")
        stat = source_path.stat()
        cache_key = (str(source_path), int(stat.st_mtime), int(stat.st_size))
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
        self.prepare_environment()
        if self._swapper is None:
            from modules.processors.frame import face_swapper as fs
            self._swapper = fs.AsyncLiveSwapper()

    def swap(self, target: Any, frame: np.ndarray,
             hair: bool = False, hair_strength: float = 1.0) -> np.ndarray:
        if self._source is None or target is None:
            return frame
        if self._swapper is not None:
            original = frame.copy()
            frame = self._swapper.swap(self._source, target, frame)
            frame = refine_face_swap(original, frame, target)
        if hair and self._hair is not None:
            frame = warp_hair_layer(frame, self._hair, getattr(target, "kps", None), hair_strength)
        return frame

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
