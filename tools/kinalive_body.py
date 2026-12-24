"""Body reshaping realtime untuk Kinalive.

MediaPipe Pose Landmarker (Apache-2.0) memberi 33 titik tubuh dan mask
segmentasi; modul ini membangun medan perpindahan (displacement field) lalu
mengaplikasikannya dengan ``cv2.remap``. Semua perhitungan berat berjalan di
grid kecil (160 px) sehingga warp per frame tetap ringan di CPU.

Slider 0..1: pinggang (waist), lengan (arms), kaki/paha-betis (legs), dan
panjang kaki (leg_length).
"""
from __future__ import annotations

import math
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

try:
    from kinalive_stabilize import OneEuroFilter
except ImportError:  # saat diimpor sebagai tools.kinalive_body
    from tools.kinalive_stabilize import OneEuroFilter

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "assets" / "local" / "models" / "pose"
POSE_MODELS = {
    "lite": "pose_landmarker_lite.task",
    "full": "pose_landmarker_full.task",
}
MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
}

# Indeks BlazePose 33 titik.
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

WARP_GRID_WIDTH = 160
INFER_INTERVAL_MS = 80.0
POSE_GRACE_S = 0.30
LANDMARK_ALPHA = 0.65
RADIUS_ALPHA = 0.40

# Porsi maksimum penyempitan pada slider = 1.0.
WAIST_STRENGTH = 0.50
ARM_STRENGTH = 0.45
LEG_STRENGTH = 0.45
LEG_LENGTH_STRENGTH = 0.22


@dataclass
class ReshapeParams:
    waist: float = 0.0
    arms: float = 0.0
    legs: float = 0.0
    leg_length: float = 0.0

    def clamped(self) -> "ReshapeParams":
        return ReshapeParams(
            waist=float(np.clip(self.waist, 0.0, 1.0)),
            arms=float(np.clip(self.arms, 0.0, 1.0)),
            legs=float(np.clip(self.legs, 0.0, 1.0)),
            leg_length=float(np.clip(self.leg_length, 0.0, 1.0)),
        )

    @property
    def active(self) -> bool:
        return max(self.waist, self.arms, self.legs, self.leg_length) > 0.005


@dataclass
class BodyPose:
    landmarks: np.ndarray  # (33, 2) piksel
    visibility: np.ndarray  # (33,)
    mask: np.ndarray | None  # float32 HxW 0..1
    radii: dict[str, float] = field(default_factory=dict)
    shoulder_width: float = 0.0
    height: int = 0
    width: int = 0


class BodyStabilizer:
    """Interpolasi pose antar frame agar warp tidak melonjak tiap inferensi.

    Pose hasil inferensi (tiap ~80 ms) dikejar dengan konstanta waktu pendek
    sehingga perubahan medan warp tersebar mulus ke beberapa frame kamera.
    """

    def __init__(self, tau: float = 0.045):
        self.tau = float(tau)
        self._lm: np.ndarray | None = None
        self._vis: np.ndarray | None = None
        self._radii: dict[str, float] = {}
        self._mask: np.ndarray | None = None
        self._t: float | None = None

    def reset(self) -> None:
        self._lm = None
        self._vis = None
        self._radii = {}
        self._mask = None
        self._t = None

    def update(self, target: BodyPose | None, now: float) -> BodyPose | None:
        if target is None:
            self.reset()
            return None
        if (self._lm is None or self._t is None or self._lm.shape != target.landmarks.shape
                or now - self._t > 0.5):
            self._lm = target.landmarks.astype(np.float32).copy()
            self._vis = target.visibility.astype(np.float32).copy()
            self._radii = {k: float(v) for k, v in target.radii.items()}
            self._mask = None if target.mask is None else target.mask.astype(np.float32).copy()
            self._t = float(now)
        else:
            dt = float(min(max(now - self._t, 1e-3), 0.25))
            self._t = float(now)
            a = 1.0 - math.exp(-dt / max(1e-3, self.tau))
            self._lm = self._lm * (1.0 - a) + target.landmarks * a
            self._vis = self._vis * (1.0 - a) + target.visibility * a
            radii: dict[str, float] = {}
            for key, value in target.radii.items():
                prev = self._radii.get(key)
                radii[key] = float(value) if prev is None else prev * (1.0 - a) + float(value) * a
            self._radii = radii
            if (self._mask is not None and target.mask is not None
                    and self._mask.shape == target.mask.shape):
                self._mask = self._mask * (1.0 - a) + target.mask * a
            else:
                self._mask = None if target.mask is None else target.mask.astype(np.float32).copy()
        return BodyPose(
            landmarks=self._lm.astype(np.float32),
            visibility=self._vis.astype(np.float32),
            mask=self._mask,
            radii=dict(self._radii),
            shoulder_width=float(target.shoulder_width),
            height=int(target.height),
            width=int(target.width),
        )


def ensure_pose_model(variant: str = "lite", model_path: str | Path | None = None) -> Path:
    path = Path(model_path) if model_path else MODEL_DIR / POSE_MODELS[variant]
    if path.is_file() and path.stat().st_size > 1024:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = MODEL_URLS[variant]
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(path)
    return path


def _smoothstep(x):
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) * 0.5


def _segment_visible(lm: np.ndarray, vis: np.ndarray, i: int, j: int,
                     width: int, height: int, min_vis: float = 0.35) -> bool:
    if vis[i] < min_vis or vis[j] < min_vis:
        return False
    a, b = lm[i], lm[j]
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return False
    margin_x, margin_y = 0.25 * width, 0.25 * height
    for p in (a, b):
        if not (-margin_x <= p[0] <= width + margin_x
                and -margin_y <= p[1] <= height + margin_y):
            return False
    return float(np.linalg.norm(b - a)) > 2.0


def measure_half_width(mask: np.ndarray, a: np.ndarray, b: np.ndarray,
                        max_r: float, samples=(0.25, 0.5, 0.75),
                        step: float = 2.0) -> float:
    """Ukur setengah lebar siluet di sekitar segmen a-b (piksel)."""
    if mask is None or mask.size == 0:
        return 0.0
    h, w = mask.shape[:2]
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 4.0 or max_r < 2.0:
        return 0.0
    normal = np.array([-d[1], d[0]], dtype=np.float32) / length
    ks = np.arange(0.0, max_r + step, step, dtype=np.float32)
    found: list[float] = []
    for t in samples:
        p = a + t * d
        cx, cy = int(round(float(p[0]))), int(round(float(p[1])))
        if not (0 <= cx < w and 0 <= cy < h):
            continue
        if mask[cy, cx] < 0.3:
            continue
        side_radii = []
        for sign in (1.0, -1.0):
            pts = p[None, :] + sign * ks[:, None] * normal[None, :]
            xs = np.rint(pts[:, 0]).astype(np.int32)
            ys = np.rint(pts[:, 1]).astype(np.int32)
            inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            vals = np.zeros(len(ks), dtype=np.float32)
            vals[inside] = mask[ys[inside], xs[inside]]
            below = np.flatnonzero(vals < 0.5)
            if len(below) and below[0] > 0:
                side_radii.append(float(ks[below[0]]))
        if side_radii:
            found.append(sum(side_radii) / len(side_radii))
    if not found:
        return 0.0
    return float(np.mean(found))


def build_pose(landmarks_px: np.ndarray, visibility: np.ndarray,
               mask: np.ndarray | None, width: int, height: int) -> BodyPose | None:
    """Hitung sumbu tubuh dan radius dari landmark piksel + mask."""
    lm = np.asarray(landmarks_px, dtype=np.float32)
    vis = np.asarray(visibility, dtype=np.float32)
    if lm.shape != (33, 2) or vis.shape != (33,):
        return None
    if not _segment_visible(lm, vis, L_SHOULDER, R_SHOULDER, width, height):
        return None
    shoulder_width = float(np.linalg.norm(lm[L_SHOULDER] - lm[R_SHOULDER]))
    if shoulder_width < 8.0:
        return None

    radii: dict[str, float] = {}

    if _segment_visible(lm, vis, L_HIP, R_HIP, width, height):
        a = _mid(lm[L_SHOULDER], lm[R_SHOULDER])
        b = _mid(lm[L_HIP], lm[R_HIP])
        r = measure_half_width(mask, a, b, max_r=0.55 * shoulder_width,
                               samples=(0.35, 0.55, 0.75)) if mask is not None else 0.0
        r = min(r, 0.50 * shoulder_width) if r > 0 else 0.32 * shoulder_width
        radii["torso"] = max(r, 0.18 * shoulder_width)

    arm_sets = (
        (L_SHOULDER, L_ELBOW, L_WRIST, "arm_l"),
        (R_SHOULDER, R_ELBOW, R_WRIST, "arm_r"),
    )
    for s, e, wri, key in arm_sets:
        for (i, j, suffix) in ((s, e, "u"), (e, wri, "f")):
            if not _segment_visible(lm, vis, i, j, width, height):
                continue
            r = measure_half_width(mask, lm[i], lm[j], max_r=0.22 * shoulder_width,
                                   samples=(0.3, 0.5, 0.7)) if mask is not None else 0.0
            r = min(r, 0.22 * shoulder_width) if r > 0 else 0.11 * shoulder_width
            radii[f"{key}_{suffix}"] = max(r, 0.06 * shoulder_width)

    leg_sets = (
        (L_HIP, L_KNEE, L_ANKLE, "leg_l"),
        (R_HIP, R_KNEE, R_ANKLE, "leg_r"),
    )
    for h_i, k_i, a_i, key in leg_sets:
        for (i, j, suffix, frac, fallback) in (
            (h_i, k_i, "u", 0.28, 0.17),
            (k_i, a_i, "f", 0.22, 0.11),
        ):
            if not _segment_visible(lm, vis, i, j, width, height):
                continue
            r = measure_half_width(mask, lm[i], lm[j], max_r=frac * shoulder_width,
                                   samples=(0.25, 0.5, 0.75)) if mask is not None else 0.0
            r = min(r, frac * shoulder_width) if r > 0 else fallback * shoulder_width
            radii[f"{key}_{suffix}"] = max(r, 0.05 * shoulder_width)

    return BodyPose(landmarks=lm, visibility=vis, mask=mask, radii=radii,
                    shoulder_width=shoulder_width, height=height, width=width)


def _add_squeeze(dx: np.ndarray, dy: np.ndarray, X: np.ndarray, Y: np.ndarray,
                 gate: np.ndarray, a: np.ndarray, b: np.ndarray,
                 radius: float, amount: float, taper: float,
                 t0: float, t1: float) -> None:
    if amount <= 1e-4 or radius <= 1.0:
        return
    vx = float(b[0] - a[0])
    vy = float(b[1] - a[1])
    len2 = vx * vx + vy * vy
    if len2 < 16.0:
        return
    r_inner = max(1.0, radius * 0.80)
    r_effect = radius * 1.30 + 8.0
    t = ((X - a[0]) * vx + (Y - a[1]) * vy) / len2
    tc = np.clip(t, 0.0, 1.0)
    px = a[0] + tc * vx
    py = a[1] + tc * vy
    rx = X - px
    ry = Y - py
    dist = np.sqrt(rx * rx + ry * ry)
    radial = 1.0 - _smoothstep((dist - r_inner) / max(1.0, r_effect - r_inner))
    tn = (t - t0) / max(1e-4, t1 - t0)
    axial = np.where((tn > 0.0) & (tn < 1.0),
                     _smoothstep(tn / taper) * _smoothstep((1.0 - tn) / taper), 0.0)
    w = radial * axial * gate * amount
    dx += rx * w
    dy += ry * w


def warp_body(frame: np.ndarray, pose: BodyPose | None, params: ReshapeParams,
              grid_width: int = WARP_GRID_WIDTH) -> np.ndarray:
    """Terapkan reshaping ke frame BGR. Mengembalikan frame baru bila aktif."""
    params = params.clamped()
    if pose is None or not params.active:
        return frame
    h, w = frame.shape[:2]
    lm = pose.landmarks
    radii = pose.radii

    gw = int(min(grid_width, max(32, w)))
    gh = int(max(24, round(h * gw / max(1, w))))
    xs = ((np.arange(gw, dtype=np.float32) + 0.5) * (w / gw) - 0.5)
    ys = ((np.arange(gh, dtype=np.float32) + 0.5) * (h / gh) - 0.5)
    X, Y = np.meshgrid(xs, ys)

    if pose.mask is not None and pose.mask.shape[:2] == (h, w):
        mask_small = cv2.resize(pose.mask, (gw, gh), interpolation=cv2.INTER_AREA)
        mask_small = cv2.GaussianBlur(mask_small, (0, 0), 1.2)
        gate = np.clip(mask_small * 1.35, 0.0, 1.0)
    else:
        gate = np.ones((gh, gw), dtype=np.float32)

    dx = np.zeros((gh, gw), dtype=np.float32)
    dy = np.zeros((gh, gw), dtype=np.float32)

    if params.waist > 0.01 and radii.get("torso", 0.0) > 0.0:
        a = _mid(lm[L_SHOULDER], lm[R_SHOULDER])
        b = _mid(lm[L_HIP], lm[R_HIP])
        _add_squeeze(dx, dy, X, Y, gate, a, b, radii["torso"],
                     params.waist * WAIST_STRENGTH, taper=0.22, t0=0.28, t1=0.92)

    if params.arms > 0.01:
        for s, e, wri, key in (
            (L_SHOULDER, L_ELBOW, L_WRIST, "arm_l"),
            (R_SHOULDER, R_ELBOW, R_WRIST, "arm_r"),
        ):
            for (i, j, suffix) in ((s, e, "u"), (e, wri, "f")):
                r = radii.get(f"{key}_{suffix}", 0.0)
                if r > 0.0:
                    _add_squeeze(dx, dy, X, Y, gate, lm[i], lm[j], r,
                                 params.arms * ARM_STRENGTH, taper=0.18, t0=0.0, t1=1.0)

    if params.legs > 0.01:
        for h_i, k_i, a_i, key in (
            (L_HIP, L_KNEE, L_ANKLE, "leg_l"),
            (R_HIP, R_KNEE, R_ANKLE, "leg_r"),
        ):
            for (i, j, suffix) in ((h_i, k_i, "u"), (k_i, a_i, "f")):
                r = radii.get(f"{key}_{suffix}", 0.0)
                if r > 0.0:
                    _add_squeeze(dx, dy, X, Y, gate, lm[i], lm[j], r,
                                 params.legs * LEG_STRENGTH, taper=0.15, t0=0.0, t1=1.0)

    if params.leg_length > 0.01:
        hip_y = float(0.5 * (lm[L_HIP, 1] + lm[R_HIP, 1]))
        hip_vis = min(float(pose.visibility[L_HIP]), float(pose.visibility[R_HIP]))
        if hip_vis > 0.3 and 0.05 * h < hip_y < 0.92 * h:
            scale = 1.0 + params.leg_length * LEG_LENGTH_STRENGTH
            trans = max(16.0, 0.06 * h)
            weight = _smoothstep((Y - hip_y) / trans)
            dy += weight * (Y - hip_y) * (1.0 / scale - 1.0)

    if not np.any(dx) and not np.any(dy):
        return frame

    map_x = cv2.resize((X + dx).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize((Y + dy).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


class BodyReshaper:
    """Pembungkus MediaPipe Pose Landmarker untuk pemakaian live."""

    def __init__(self, model_path: str | Path | None = None, variant: str = "lite",
                 infer_interval_ms: float = INFER_INTERVAL_MS,
                 log: Callable[[str], None] | None = None,
                 async_infer: bool = False):
        self.variant = variant
        self.infer_interval_ms = float(infer_interval_ms)
        self.log = log or (lambda _m: None)
        self._async = bool(async_infer)
        self._model_path = ensure_pose_model(variant, model_path)
        self.model_path = self._model_path
        self._worker: threading.Thread | None = None
        self._job_lock = threading.Lock()
        self._job_cond = threading.Condition(self._job_lock)
        self._pose_lock = threading.Lock()
        self._pending_frame: np.ndarray | None = None
        self._pending_now = 0.0
        self._worker_stop = False
        self._infer_busy = False
        self._last_submit = -1e9
        self._latest_pose: BodyPose | None = None
        self._t0 = time.monotonic()
        self._last_ts = 0
        self._last_infer = -1e9
        self._last_pose_time = -1e9
        self._pose: BodyPose | None = None
        self._smooth_lm: np.ndarray | None = None
        self._smooth_vis: np.ndarray | None = None
        self._smooth_radii: dict[str, float] = {}
        self._lm_filter = OneEuroFilter(min_cutoff=1.1, beta=0.010)
        self._vis_filter = OneEuroFilter(min_cutoff=0.8, beta=0.002)
        self._radius_filters: dict[str, OneEuroFilter] = {}
        self._stabilizer = BodyStabilizer(tau=0.045)
        self._error_logged = False
        self._init_landmarker()

    def _init_landmarker(self) -> None:
        import mediapipe as mp  # impor lambat agar modul tetap ringan
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self._model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            output_segmentation_masks=True,
            min_pose_detection_confidence=0.4,
            min_pose_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def _reset_smoothing(self) -> None:
        self._pose = None
        self._smooth_lm = None
        self._smooth_vis = None
        self._smooth_radii = {}
        self._radius_filters = {}
        self._lm_filter.reset()
        self._vis_filter.reset()
        self._stabilizer.reset()

    def _ensure_worker(self) -> None:
        if not self._async:
            return
        thread = self._worker
        if thread is not None and thread.is_alive():
            return
        self._worker_stop = False
        thread = threading.Thread(target=self._worker_loop, name="Kinalive.BodyInfer", daemon=True)
        self._worker = thread
        thread.start()

    def _worker_loop(self) -> None:
        while True:
            with self._job_lock:
                while not self._worker_stop and self._pending_frame is None:
                    self._job_cond.wait(timeout=0.5)
                if self._worker_stop:
                    self._pending_frame = None
                    return
                frame = self._pending_frame
                now = self._pending_now
                self._pending_frame = None
                self._infer_busy = True
            try:
                self._infer(frame, now)
                with self._pose_lock:
                    self._latest_pose = self._pose
            except Exception as exc:
                if not self._error_logged:
                    self._error_logged = True
                    self.log(f"Body pose gagal: {exc}")
                with self._pose_lock:
                    self._latest_pose = None
            finally:
                with self._job_lock:
                    self._infer_busy = False
                    self._job_cond.notify_all()

    def _submit_async(self, frame: np.ndarray, now: float) -> None:
        self._ensure_worker()
        if self._worker is None:
            return
        with self._job_lock:
            if self._worker_stop:
                return
            pending = self._pending_frame is not None
            due = (now - self._last_submit) * 1000.0 >= self.infer_interval_ms
            if pending and not due:
                return
            # Satu slot terbaru: bila worker masih sibuk, frame lama dibuang.
            self._pending_frame = frame.copy()
            self._pending_now = now
            self._last_submit = now
            self._job_cond.notify()

    def close(self) -> None:
        thread = getattr(self, "_worker", None)
        if thread is not None:
            with self._job_lock:
                self._worker_stop = True
                self._pending_frame = None
                self._job_cond.notify_all()
            if thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=3.0)
            self._worker = None
            if thread.is_alive() and thread is not threading.current_thread():
                # Worker masih memakai landmarker; jangan ditutup dari thread lain.
                return
        landmarker = getattr(self, "_landmarker", None)
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def _extract_mask(self, result, w: int, h: int) -> np.ndarray | None:
        masks = getattr(result, "segmentation_masks", None)
        if not masks:
            return None
        try:
            raw = masks[0].numpy_view()
            arr = np.asarray(raw)
        except Exception:
            return None
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        else:
            arr = arr.astype(np.float32)
            if arr.size and float(arr.max()) > 1.5:
                arr = arr / 255.0
        arr = np.clip(arr, 0.0, 1.0)
        if arr.shape != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
        return arr

    def _infer(self, frame: np.ndarray, now: float) -> None:
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = max(int((now - self._t0) * 1000.0), self._last_ts + 1)
        result = self._landmarker.detect_for_video(mp_image, ts)
        self._last_ts = ts
        self._last_infer = now
        pose_landmarks = getattr(result, "pose_landmarks", None)
        if not pose_landmarks:
            if self._pose is not None and now - self._last_pose_time > POSE_GRACE_S:
                self._reset_smoothing()
            return
        lms = pose_landmarks[0]
        lm_px = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float32)
        vis = np.array([getattr(p, "visibility", 1.0) for p in lms], dtype=np.float32)
        mask = self._extract_mask(result, w, h)
        pose = build_pose(lm_px, vis, mask, w, h)
        if pose is None:
            if self._pose is not None and now - self._last_pose_time > POSE_GRACE_S:
                self._reset_smoothing()
            return

        if self._smooth_lm is None or now - self._last_pose_time > POSE_GRACE_S:
            self._lm_filter.reset()
            self._vis_filter.reset()
            self._radius_filters = {}
        self._smooth_lm = self._lm_filter.filter(pose.landmarks, now)
        self._smooth_vis = self._vis_filter.filter(pose.visibility, now)
        smooth_radii: dict[str, float] = {}
        for key, value in pose.radii.items():
            flt = self._radius_filters.get(key)
            if flt is None:
                flt = OneEuroFilter(min_cutoff=0.9, beta=0.004)
                self._radius_filters[key] = flt
            smooth_radii[key] = float(flt.filter(np.array([value], dtype=np.float32), now)[0])
        self._smooth_radii = smooth_radii
        pose.landmarks = self._smooth_lm.astype(np.float32)
        pose.visibility = self._smooth_vis.astype(np.float32)
        pose.radii = dict(self._smooth_radii)
        self._pose = pose
        self._last_pose_time = now

    def process(self, frame: np.ndarray, params: ReshapeParams,
                now: float | None = None) -> tuple[np.ndarray, dict]:
        """Kembalikan (frame, info). Frame asli dikembalikan bila tidak aktif."""
        params = params.clamped()
        info = {"pose": False, "ms": 0.0}
        if not params.active:
            return frame, info
        now = time.monotonic() if now is None else now
        t_start = time.perf_counter()
        if self._async:
            try:
                self._submit_async(frame, now)
            except Exception as exc:
                if not self._error_logged:
                    self._error_logged = True
                    self.log(f"Body pose gagal: {exc}")
            with self._pose_lock:
                snapshot = self._latest_pose
            display = self._stabilizer.update(snapshot, now)
        else:
            try:
                if (now - self._last_infer) * 1000.0 >= self.infer_interval_ms or self._last_pose_time < 0:
                    self._infer(frame, now)
            except Exception as exc:
                if not self._error_logged:
                    self._error_logged = True
                    self.log(f"Body pose gagal: {exc}")
            display = self._stabilizer.update(self._pose, now)
        out = warp_body(frame, display, params)
        info["pose"] = display is not None
        info["ms"] = (time.perf_counter() - t_start) * 1000.0
        return out, info
