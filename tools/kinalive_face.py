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
DEFAULT_FACE = ROOT / "assets" / "local" / "face" / "kina_face.png"

# Cache embedding wajah sumber agar restart kamera tidak memuat ulang InsightFace.
_SOURCE_CACHE: dict[tuple[str, int, int], Any] = {}

# Indeks Face Mesh MediaPipe untuk lima titik alignment ArcFace.
_EYE_A = (33, 133)
_EYE_B = (362, 263)
_NOSE = 1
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


def face_from_mesh(landmarks_px: np.ndarray) -> SimpleNamespace | None:
    """Ubah 468 titik wajah (piksel) menjadi target ber-kps 5 titik."""
    pts = np.asarray(landmarks_px, dtype=np.float32)
    if pts.shape[0] < 300 or pts.shape[1] < 2:
        return None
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


class FaceSwapEngine:
    """Akses FaceLive (InsightFace + InSwapper) tanpa membuka UI FaceLive."""

    def __init__(self, log: Callable[[str], None] | None = None):
        self.log = log or (lambda _m: None)
        self._prepared = False
        self._swapper: Any = None
        self._source: Any = None
        self._source_path: str | None = None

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
            return cached
        from modules import imread_unicode
        from modules.face_analyser import get_one_face

        img = imread_unicode(str(source_path))
        if img is None:
            raise RuntimeError(f"Gagal membaca foto wajah: {path}")
        face = get_one_face(img)
        if face is None:
            raise RuntimeError(f"Tidak ada wajah terdeteksi di {source_path.name}")
        if len(_SOURCE_CACHE) >= 8:
            _SOURCE_CACHE.clear()
        _SOURCE_CACHE[cache_key] = face
        self._source = face
        self._source_path = str(source_path)
        return face

    def ensure_swapper(self) -> None:
        self.prepare_environment()
        if self._swapper is None:
            from modules.processors.frame import face_swapper as fs
            self._swapper = fs.AsyncLiveSwapper()

    def swap(self, target: Any, frame: np.ndarray) -> np.ndarray:
        if self._swapper is None or self._source is None or target is None:
            return frame
        return self._swapper.swap(self._source, target, frame)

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
