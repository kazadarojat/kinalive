"""Pipeline visual live: kamera -> body reshape -> face swap -> preview/live.

Berjalan di thread daemon sendiri; UI menerima frame RGB dan statistik lewat
callback. Tidak bergantung pada OBS atau UI FaceLive.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from typing import Callable

import cv2
import numpy as np

try:
    from kinalive_body import BodyReshaper, ReshapeParams
    from kinalive_face import FaceStabilizer, FaceSwapEngine, FaceTracker
except ImportError:  # saat diimpor sebagai tools.kinalive_visual
    from tools.kinalive_body import BodyReshaper, ReshapeParams
    from tools.kinalive_face import FaceStabilizer, FaceSwapEngine, FaceTracker

FACE_TRACK_MS = float(os.environ.get("KINALIVE_FACE_TRACK_MS", "33"))
BODY_INFER_MS = float(os.environ.get("KINALIVE_BODY_MS", "80"))
FACE_LOSS_GRACE_S = 0.30
STATS_INTERVAL_S = 0.25


def enhance_low_light(frame: np.ndarray) -> np.ndarray:
    """Angkat bayangan gelap dan kurangi bising sebelum tracking dan face swap.

    Hanya bekerja pada kanal luminance agar cepat (~10-15 ms di 640x480) dan
    adaptif: kamera yang sudah terang dibiarkan apa adanya.
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3 or frame.size == 0:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lum = lab[..., 0]
    sample = lum[::4, ::4]
    dark = float(np.clip((140.0 - float(np.percentile(sample, 20))) / 90.0, 0.0, 1.0))
    if dark <= 0.03:
        return frame
    gamma = 1.0 - 0.22 * dark
    clip = 1.0 + 0.45 * dark
    tone_lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0,
                       0.0, 255.0).astype(np.uint8)
    l8 = cv2.bilateralFilter(lum, 5, 26, 5)
    l8 = cv2.LUT(l8, tone_lut)
    l8 = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l8)
    lab[..., 0] = l8
    sat_lut = np.clip(128.0 + (np.arange(256, dtype=np.float32) - 128.0) * (1.0 + 0.04 * dark),
                      0.0, 255.0).astype(np.uint8)
    lab[..., 1] = cv2.LUT(cv2.GaussianBlur(lab[..., 1], (3, 3), 0), sat_lut)
    lab[..., 2] = cv2.LUT(cv2.GaussianBlur(lab[..., 2], (3, 3), 0), sat_lut)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), 1.2)
    k = 0.20 * dark
    return cv2.addWeighted(out, 1.0 + k, blur, -k, 0.0)


def _dshow_video_names() -> list[str]:
    """Daftar nama kamera DirectShow lewat ffmpeg (urutan = indeks OpenCV)."""
    if os.name != "nt":
        return []
    try:
        from kinalive_stream import find_ffmpeg
        ffmpeg = find_ffmpeg()
    except Exception:
        ffmpeg = None
    if not ffmpeg:
        return []
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            capture_output=True, text=True, errors="replace", timeout=6,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        text = (proc.stderr or "") + "\n" + (proc.stdout or "")
    except Exception:
        return []
    names: list[str] = []
    for line in text.splitlines():
        match = re.search(r'"([^"]+)"\s+\(video\)', line)
        if match:
            name = match.group(1).strip()
            if name and name not in names:
                names.append(name)
    return names


def _probe_cameras(max_probe: int) -> list[tuple[int, str]]:
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    found: list[tuple[int, str]] = []
    for index in range(max(1, int(max_probe))):
        cap = None
        try:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                continue
            ok, _frame = cap.read()
            if ok:
                found.append((index, f"Kamera {index}"))
        except Exception:
            pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return found


def list_camera_devices(max_probe: int = 6) -> list[tuple[int, str]]:
    """Daftar (indeks, nama) kamera yang bisa dipilih di UI."""
    try:
        names = _dshow_video_names()
    except Exception:
        names = []
    if names:
        return list(enumerate(names))
    try:
        found = _probe_cameras(max_probe)
    except Exception:
        found = []
    if found:
        return found
    return [(i, f"Kamera {i}") for i in range(4)]


class CameraGrabber:
    """Thread pembaca kamera: hanya frame terbaru yang disimpan (tanpa antrean)."""

    def __init__(self, cap: cv2.VideoCapture, first_frame: np.ndarray | None = None,
                 max_fails: int = 20):
        self._cap = cap
        self._max_fails = max(1, int(max_fails))
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 1 if first_frame is not None else 0
        if first_frame is not None:
            self._frame = first_frame
        self._error: str | None = None
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="Kinalive.Camera", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> bool:
        self._halt.set()
        with self._cond:
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
            return not thread.is_alive()
        return True

    def error(self) -> str | None:
        with self._cond:
            return self._error

    def wait_latest(self, last_seq: int, timeout: float = 0.5
                    ) -> tuple[int, np.ndarray | None]:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while True:
                if self._seq > last_seq and self._seq != 0 and self._frame is not None:
                    return self._seq, self._frame.copy()
                if self._error is not None or self._halt.is_set():
                    return last_seq, None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return last_seq, None
                self._cond.wait(remaining)

    def _fail(self, message: str) -> None:
        with self._cond:
            if self._error is None:
                self._error = message
            self._cond.notify_all()

    def _loop(self) -> None:
        fails = 0
        while not self._halt.is_set():
            try:
                ok, frame = self._cap.read()
            except Exception as exc:
                self._fail(f"Kamera berhenti mengirim gambar: {exc}")
                return
            if self._halt.is_set():
                return
            if not ok or frame is None:
                fails += 1
                if fails >= self._max_fails:
                    self._fail("Kamera berhenti mengirim gambar.")
                    return
                self._halt.wait(0.02)
                continue
            fails = 0
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()


class VisualPipeline:
    def __init__(self, gen: int, config: dict,
                 on_preview: Callable[[np.ndarray, int], None],
                 on_stats: Callable[[dict], None],
                 on_log: Callable[[str], None],
                 on_camera_ready: Callable[[int, int], None],
                 on_error: Callable[[str], None],
                 on_done: Callable[[int], None]):
        self.gen = gen
        self._config = dict(config)
        self._config_lock = threading.Lock()
        self._sink_lock = threading.Lock()
        self._frame_sink: Callable[[np.ndarray], None] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._on_preview = on_preview
        self._on_stats = on_stats
        self._on_log = on_log
        self._on_camera_ready = on_camera_ready
        self._on_error = on_error
        self._on_done = on_done

    def set_config(self, **kwargs) -> None:
        with self._config_lock:
            self._config.update(kwargs)

    def snapshot_config(self) -> dict:
        with self._config_lock:
            return dict(self._config)

    def set_frame_sink(self, sink: Callable[[np.ndarray], None] | None) -> None:
        with self._sink_lock:
            self._frame_sink = sink

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name=f"Kinalive.Visual{self.gen}", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 6.0) -> bool:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            return not thread.is_alive()
        return True

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _safe(self, callback: Callable, *args) -> None:
        try:
            callback(*args)
        except Exception:
            pass

    def _run(self) -> None:
        cfg = self.snapshot_config()
        index = int(cfg.get("camera_index", 0))
        cap = None
        grabber = None
        body = None
        engine = None
        tracker = None
        face_stab = FaceStabilizer()
        try:
            camera_name = str(cfg.get("camera_name") or "").strip()
            camera_label = f"Kamera {index}" + (f" ({camera_name})" if camera_name else "")
            backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                self._safe(self._on_error, f"{camera_label} tidak dapat dibuka. Pilih kamera lain atau tutup aplikasi yang memakai kamera.")
                return
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg.get("capture_width", 640)))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg.get("capture_height", 480)))
            cap.set(cv2.CAP_PROP_FPS, 30)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            ok, first = cap.read()
            if not ok or first is None:
                self._safe(self._on_error, f"{camera_label} terbuka tetapi tidak mengirim gambar.")
                return
            h0, w0 = first.shape[:2]
            self._safe(self._on_camera_ready, int(w0), int(h0))
            self._safe(self._on_log, f"{camera_label} aktif ({w0}x{h0}).")
            grabber = CameraGrabber(cap, first_frame=first)
            grabber.start()

            body_failed = False
            loaded_face_key: tuple | None = None
            face_error_key: tuple | None = None
            face_loading_key: tuple | None = None
            face_loader: dict = {"result": None}
            face_loader_lock = threading.Lock()

            def _face_load_worker(load_key: tuple, path: str) -> None:
                eng = None
                trk = None
                err = None
                try:
                    eng = FaceSwapEngine(log=self._on_log)
                    eng.load_source(path)
                    trk = FaceTracker(log=self._on_log)
                    eng.ensure_swapper()
                except Exception as exc:
                    err = str(exc)
                    for obj in (trk, eng):
                        if obj is not None:
                            try:
                                obj.close()
                            except Exception:
                                pass
                    eng = None
                    trk = None
                if self._stop.is_set():
                    for obj in (trk, eng):
                        if obj is not None:
                            try:
                                obj.close()
                            except Exception:
                                pass
                    return
                with face_loader_lock:
                    face_loader["result"] = (load_key, eng, trk, err)
                if self._stop.is_set():
                    with face_loader_lock:
                        late = face_loader["result"]
                        face_loader["result"] = None
                    if late is not None:
                        _, late_eng, late_trk, _ = late
                        for obj in (late_trk, late_eng):
                            if obj is not None:
                                try:
                                    obj.close()
                                except Exception:
                                    pass

            last_target = None
            last_face_seen = 0.0
            last_face_detect = -1e9
            last_clear_done = True
            fps = 0.0
            last_stats = time.perf_counter()
            stats_frames = 0
            last_seq = 0
            frame = None

            while not self._stop.is_set():
                seq, frame = grabber.wait_latest(last_seq, timeout=0.5)
                if frame is None:
                    err = grabber.error()
                    if err is not None:
                        self._safe(self._on_error, err)
                        break
                    continue
                last_seq = seq
                cfg = self.snapshot_config()

                if cfg.get("mirror", True):
                    frame = cv2.flip(frame, 1)
                if cfg.get("enhance", True):
                    frame = enhance_low_light(frame)

                params = ReshapeParams(
                    waist=float(cfg.get("waist", 0)) / 100.0,
                    arms=float(cfg.get("arms", 0)) / 100.0,
                    legs=float(cfg.get("legs", 0)) / 100.0,
                    leg_length=float(cfg.get("leg_length", 0)) / 100.0,
                )
                body_requested = bool(cfg.get("reshape_enabled", True)) and params.active
                body_ms = 0.0
                pose_ok = False
                body_on = False
                if body_requested and body is None and not body_failed:
                    try:
                        self._safe(self._on_log, "Memuat model pose tubuh...")
                        body = BodyReshaper(infer_interval_ms=BODY_INFER_MS, log=self._on_log,
                                            async_infer=True)
                    except Exception as exc:
                        body_failed = True
                        self._safe(self._on_log, f"Ubah bentuk tubuh tidak aktif: {exc}")
                if body_requested and body is not None:
                    try:
                        frame, binfo = body.process(frame, params)
                        body_ms = float(binfo.get("ms") or 0.0)
                        pose_ok = bool(binfo.get("pose"))
                        body_on = True
                    except Exception as exc:
                        body_failed = True
                        self._safe(self._on_log, f"Ubah bentuk tubuh berhenti: {exc}")
                        try:
                            body.close()
                        except Exception:
                            pass
                        body = None

                face_requested = bool(cfg.get("face_swap", False))
                face_on = False
                face_found = False
                face_tracked = False
                face_ms = 0.0
                face_model_ready = False
                face_key = (str(cfg.get("face_path") or ""), int(cfg.get("face_gen", 0)))

                with face_loader_lock:
                    load_result = face_loader["result"]
                    if load_result is not None:
                        face_loader["result"] = None
                if load_result is not None:
                    r_key, r_engine, r_tracker, r_err = load_result
                    if face_loading_key == r_key:
                        face_loading_key = None
                    if face_requested and r_key == face_key and not r_err:
                        old_engine, old_tracker = engine, tracker
                        engine, tracker = r_engine, r_tracker
                        for obj in (old_tracker, old_engine):
                            if obj is not None:
                                try:
                                    obj.close()
                                except Exception:
                                    pass
                        loaded_face_key = r_key
                        face_error_key = None
                        last_target = None
                        last_clear_done = True
                        face_stab.reset()
                        self._safe(self._on_log, "Face swap siap; tracking + swap aktif.")
                    else:
                        for obj in (r_tracker, r_engine):
                            if obj is not None:
                                try:
                                    obj.close()
                                except Exception:
                                    pass
                        if r_err and face_requested and r_key == face_key:
                            face_error_key = r_key
                            self._safe(self._on_log, f"Face swap tidak aktif: {r_err}")

                if not face_requested:
                    if engine is not None and not last_clear_done:
                        engine.clear()
                        last_clear_done = True
                    last_target = None
                    face_stab.reset()
                else:
                    if not face_key[0]:
                        if face_error_key != face_key:
                            face_error_key = face_key
                            self._safe(self._on_log, "Face swap menunggu foto wajah dipilih.")
                    elif (face_key != loaded_face_key and face_key != face_error_key
                          and face_loading_key is None):
                        face_loading_key = face_key
                        self._safe(
                            self._on_log,
                            f"Memuat model wajah dari {os.path.basename(face_key[0])} (di latar belakang)...")
                        threading.Thread(
                            target=_face_load_worker, args=(face_key, face_key[0]),
                            name="Kinalive.FaceLoad", daemon=True,
                        ).start()

                    ready = loaded_face_key == face_key and engine is not None and tracker is not None
                    if ready:
                        face_on = True
                        last_clear_done = False
                        now = time.monotonic()
                        if now - last_face_detect >= FACE_TRACK_MS / 1000.0:
                            t0 = time.perf_counter()
                            try:
                                target = tracker.detect(frame, now)
                            except Exception as exc:
                                target = None
                                self._safe(self._on_log, f"Tracking wajah gagal: {exc}")
                            face_ms = (time.perf_counter() - t0) * 1000.0
                            last_face_detect = now
                            if target is not None:
                                last_target = target
                                last_face_seen = now
                            elif last_target is not None and now - last_face_seen > FACE_LOSS_GRACE_S:
                                engine.clear()
                                last_target = None
                                face_stab.reset()
                        stable_target = face_stab.update(last_target, now) if last_target is not None else None
                        if stable_target is not None:
                            face_tracked = True
                            try:
                                frame = engine.swap(
                                    stable_target, frame,
                                    hair=bool(cfg.get("hair_swap", True)),
                                    hair_strength=float(cfg.get("hair_strength", 1.0)),
                                    mouth=float(cfg.get("mouth_mask", 0.0)),
                                    forehead=float(cfg.get("forehead", 1.0)),
                                    opacity=float(cfg.get("opacity", 1.0)),
                                )
                                face_found = bool(getattr(engine, "last_swap_applied", False))
                            except Exception as exc:
                                self._safe(self._on_log, f"Swap wajah gagal: {exc}")
                        face_model_ready = engine.model_loaded()

                with self._sink_lock:
                    sink = self._frame_sink
                if sink is not None:
                    try:
                        sink(frame)
                    except Exception:
                        pass

                now = time.perf_counter()
                stats_frames += 1
                if now - last_stats >= STATS_INTERVAL_S:
                    interval = max(1e-6, now - last_stats)
                    fps = stats_frames / interval
                    stats_frames = 0
                    last_stats = now
                    h, w = frame.shape[:2]
                    self._safe(self._on_stats, {
                        "gen": self.gen,
                        "fps": round(fps, 1),
                        "width": int(w),
                        "height": int(h),
                        "body_ms": round(body_ms, 1),
                        "body_on": body_on,
                        "pose": pose_ok,
                        "face_ms": round(face_ms, 1),
                        "face_on": face_on,
                        "face": face_found,
                        "face_tracked": face_tracked,
                        "face_ready": face_model_ready,
                        "face_loading": face_loading_key is not None,
                    })
                try:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                except Exception:
                    rgb = frame[:, :, ::-1].copy()
                self._safe(self._on_preview, rgb, self.gen)
        except Exception as exc:
            self._safe(self._on_error, f"Pipeline visual berhenti: {exc}")
        finally:
            if grabber is not None:
                try:
                    grabber.stop(timeout=3.0)
                except Exception:
                    pass
            try:
                if cap is not None:
                    cap.release()
            except Exception:
                pass
            for obj in (body, tracker, engine):
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        pass
            self._safe(self._on_done, self.gen)