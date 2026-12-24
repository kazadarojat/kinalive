"""Kirim live langsung dari Kinalive lewat FFmpeg (tanpa OBS).

Frame hasil olahan (BGR) dikirim ke ffmpeg sebagai rawvideo, audio diambil
dari perangkat dshow (biasanya CABLE Output), lalu di-encode H.264/AAC ke
RTMP. Writer thread menjaga ritme fps konstan dan hanya memakai frame terbaru.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

try:
    import kinalive_realtime as rt
except ImportError:
    from tools import kinalive_realtime as rt

CREATE_NO_WINDOW = 0x08000000
DEFAULT_FPS = 30


def find_ffmpeg() -> str | None:
    env = os.environ.get("KINALIVE_FFMPEG")
    if env and Path(env).is_file():
        return env
    candidates = [rt.FFMPEG_BIN / "ffmpeg.exe", Path(r"C:\ffmpeg\bin\ffmpeg.exe")]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return shutil.which("ffmpeg")


def _even(n: int) -> int:
    return max(2, int(n) - (int(n) % 2))


def x264_threads() -> int:
    """Batasi thread encoder agar CPU tidak dipakai habis dan suara tetap mulus."""
    env = os.environ.get("KINALIVE_X264_THREADS")
    if env:
        try:
            return max(1, min(16, int(env)))
        except Exception:
            pass
    cpus = os.cpu_count() or 4
    return max(2, min(4, cpus // 4))


def compose_frame(frame: np.ndarray, target_size: tuple[int, int] | None) -> np.ndarray:
    """Sesuaikan frame ke ukuran live; rasio berbeda diisi latar blur."""
    if target_size is None:
        h, w = frame.shape[:2]
        if w % 2 == 0 and h % 2 == 0:
            return frame
        return cv2.resize(frame, (_even(w), _even(h)), interpolation=cv2.INTER_AREA)
    out_w, out_h = _even(target_size[0]), _even(target_size[1])
    h, w = frame.shape[:2]
    if w == out_w and h == out_h:
        return frame
    scale = min(out_w / max(1, w), out_h / max(1, h))
    nw = _even(round(w * scale))
    nh = _even(round(h * scale))
    if nw > out_w:
        nw = out_w
    if nh > out_h:
        nh = out_h
    small_w, small_h = max(8, out_w // 10), max(8, out_h // 10)
    bg = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
    bg = cv2.GaussianBlur(bg, (0, 0), 1.0)
    bg = cv2.resize(bg, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    bg = cv2.convertScaleAbs(bg, alpha=0.55)
    fg = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = (out_w - nw) // 2
    y = (out_h - nh) // 2
    bg[y:y + nh, x:x + nw] = fg
    return bg


def build_ffmpeg_command(ffmpeg: str, url: str, size: tuple[int, int], fps: int,
                         audio_device: str | None, bitrate_kbps: int) -> list[str]:
    w, h = _even(size[0]), _even(size[1])
    cmd = [
        ffmpeg, "-hide_banner", "-nostats", "-loglevel", "warning",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(int(fps)),
        "-i", "pipe:0",
    ]
    if audio_device:
        cmd += [
            "-thread_queue_size", "512", "-f", "dshow", "-rtbufsize", "64M",
            "-i", f"audio={audio_device}",
        ]
    cmd += ["-map", "0:v:0"]
    if audio_device:
        cmd += ["-map", "1:a:0"]
    bitrate = max(500, int(bitrate_kbps))
    cmd += [
        "-threads", str(x264_threads()),
        "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
        "-pix_fmt", "yuv420p",
        "-b:v", f"{bitrate}k", "-maxrate", f"{int(bitrate * 1.2)}k",
        "-bufsize", f"{bitrate * 2}k",
        "-g", str(int(fps) * 2), "-keyint_min", str(int(fps) * 2), "-sc_threshold", "0",
    ]
    if audio_device:
        cmd += ["-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]
    cmd += ["-f", "flv", url]
    return cmd


class RtmpStreamer:
    def __init__(self, url: str, size: tuple[int, int], fps: int = DEFAULT_FPS,
                 audio_device: str | None = None, bitrate_kbps: int = 4500,
                 log: Callable[[str], None] | None = None,
                 on_error: Callable[[str], None] | None = None):
        self.url = url
        self.size = (_even(size[0]), _even(size[1]))
        self.fps = max(5, int(fps))
        self.audio_device = (audio_device or "").strip() or None
        self.bitrate_kbps = int(bitrate_kbps)
        self.log = log or (lambda _m: None)
        self.on_error = on_error or (lambda _m: None)

        self._proc: subprocess.Popen | None = None
        self._cond = threading.Condition()
        self._latest: np.ndarray | None = None
        self._has_new = False
        self._stop = threading.Event()
        self._writer: threading.Thread | None = None
        self._reader: threading.Thread | None = None
        self._lines: deque[str] = deque(maxlen=25)
        self._error: str | None = None
        self._started_at = 0.0
        self._frames_written = 0
        self._ffmpeg = ""

    def start(self) -> None:
        if self.is_running():
            return
        if not self.url.strip():
            raise RuntimeError("URL RTMP belum diisi.")
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("ffmpeg tidak ditemukan. Pasang ffmpeg atau atur KINALIVE_FFMPEG.")
        self._ffmpeg = ffmpeg
        cmd = build_ffmpeg_command(ffmpeg, self.url.strip(), self.size, self.fps,
                                   self.audio_device, self.bitrate_kbps)
        flags = CREATE_NO_WINDOW if os.name == "nt" else 0
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=flags,
        )
        self._stop.clear()
        self._error = None
        self._latest = None
        self._has_new = False
        self._lines.clear()
        self._frames_written = 0
        self._started_at = time.perf_counter()
        self._reader = threading.Thread(target=self._read_stderr, name="Kinalive.FFmpegLog", daemon=True)
        self._writer = threading.Thread(target=self._write_loop, name="Kinalive.StreamWriter", daemon=True)
        self._reader.start()
        self._writer.start()
        self.log(f"[Live] Mengirim ke {self._target_label()} ({self.size[0]}x{self.size[1]} @ {self.fps} fps).")

    def _target_label(self) -> str:
        url = self.url
        if "://" in url:
            base = url.split("://", 1)[0] + "://"
            rest = url.split("://", 1)[1]
            host = rest.split("/", 1)[0]
            return f"{base}{host}/... (kunci disembunyikan)"
        return url

    def _read_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            for raw in iter(proc.stderr.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip()
                if not line:
                    continue
                self._lines.append(line)
        except Exception:
            pass
        finally:
            try:
                proc.stderr.close()
            except Exception:
                pass

    def offer(self, frame: np.ndarray) -> None:
        """Simpan frame terbaru (non-blocking); frame lama otomatis diganti."""
        if self._proc is None:
            return
        with self._cond:
            self._latest = frame
            self._has_new = True
            self._cond.notify_all()

    def _fail(self, message: str) -> None:
        if self._error is None:
            self._error = message
            tail = " | ".join(list(self._lines)[-3:])
            detail = f"{message} ({tail})" if tail else message
            self.log(f"[Live] GAGAL: {detail}")
            self.on_error(detail)

    def _write_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            return
        interval = 1.0 / self.fps
        last: np.ndarray | None = None
        with self._cond:
            while not self._stop.is_set() and self._latest is None:
                self._cond.wait(timeout=0.1)
            if self._stop.is_set():
                return
            last = self._latest
            self._latest = None
            self._has_new = False
        next_t = time.perf_counter() + interval
        try:
            while not self._stop.is_set():
                while not self._stop.is_set():
                    wait = next_t - time.perf_counter()
                    if wait <= 0:
                        break
                    self._stop.wait(min(wait, 0.05))
                if self._stop.is_set():
                    break
                with self._cond:
                    if self._latest is not None:
                        last = self._latest
                        self._latest = None
                        self._has_new = False
                if proc.poll() is not None:
                    self._fail("ffmpeg berhenti sebelum live selesai.")
                    break
                frame = compose_frame(last, self.size)
                try:
                    proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                    proc.stdin.flush()
                    self._frames_written += 1
                except (BrokenPipeError, OSError) as exc:
                    tail = " | ".join(list(self._lines)[-2:])
                    if tail:
                        self._fail(f"ffmpeg berhenti: {tail}")
                    else:
                        self._fail(f"Koneksi live terputus: {exc}")
                    break
                now = time.perf_counter()
                next_t += interval
                if next_t < now:
                    next_t = now
        finally:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass

    def is_running(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None and not self._stop.is_set()

    def status(self) -> dict:
        return {
            "running": self.is_running(),
            "frames": self._frames_written,
            "error": self._error or (" ".join(list(self._lines)[-1:]) if not self.is_running() and self._proc and self._proc.poll() not in (None, 0) else None),
            "last_lines": list(self._lines)[-5:],
        }

    def stop(self) -> None:
        proc = self._proc
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        writer = self._writer
        if writer is not None and writer.is_alive():
            writer.join(timeout=3.0)
        if proc is not None:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            reader = self._reader
            if reader is not None and reader.is_alive():
                reader.join(timeout=1.0)
            if proc.poll() not in (None, 0) and self._error is None:
                tail = " | ".join(list(self._lines)[-3:])
                self._error = tail or f"ffmpeg exit code {proc.returncode}"
        self._proc = None
        self._writer = None
        self._reader = None
        if self._started_at:
            elapsed = max(0.001, time.perf_counter() - self._started_at)
            self.log(f"[Live] Dihentikan setelah {self._frames_written} frame "
                     f"({elapsed:.1f} s, {self._frames_written / elapsed:.1f} fps).")
