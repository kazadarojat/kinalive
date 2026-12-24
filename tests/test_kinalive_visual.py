"""Tes CameraGrabber: thread kamera hanya menyimpan frame terbaru."""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from kinalive_visual import CameraGrabber  # noqa: E402


class _SeqCap:
    """Kamera palsu: nilai pixel = nomor frame."""

    def __init__(self, fail_from: int | None = None, error: Exception | None = None,
                 delay: float = 0.0):
        self.n = 0
        self.fail_from = fail_from
        self.error = error
        self.delay = delay
        self.released = False

    def read(self):
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        if self.fail_from is not None and self.n >= self.fail_from:
            return False, None
        self.n += 1
        frame = np.full((8, 10, 3), self.n % 256, dtype=np.uint8)
        return True, frame

    def release(self):
        self.released = True


def _wait_seq(grabber: CameraGrabber, last_seq: int, target: int, timeout: float = 2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        seq, frame = grabber.wait_latest(last_seq, timeout=0.2)
        if frame is not None:
            last_seq = seq
            if seq >= target:
                return seq, frame
        else:
            time.sleep(0.01)
    return last_seq, None


class CameraGrabberTest(unittest.TestCase):
    def test_latest_frame_only_skips_backlog(self):
        cap = _SeqCap()
        grabber = CameraGrabber(cap)
        grabber.start()
        try:
            seq1, frame1 = grabber.wait_latest(0, timeout=1.0)
            self.assertGreaterEqual(seq1, 1)
            self.assertIsNotNone(frame1)
            self.assertEqual(int(frame1[0, 0, 0]), seq1 % 256)
            time.sleep(0.08)  # biarkan kamera palsu memproduksi banyak frame
            seq2, frame2 = grabber.wait_latest(seq1, timeout=1.0)
            self.assertGreater(seq2, seq1 + 1)
            self.assertEqual(int(frame2[0, 0, 0]), seq2 % 256)
            # Frame berikutnya selalu >= seq terakhir yang dikembalikan.
            seq3, _ = _wait_seq(grabber, seq2, seq2 + 1)
            self.assertGreater(seq3, seq2)
        finally:
            self.assertTrue(grabber.stop(timeout=2.0))

    def test_seed_frame_dan_salinan_terpisah(self):
        first = np.full((8, 10, 3), 77, dtype=np.uint8)
        cap = _SeqCap(delay=0.05)
        grabber = CameraGrabber(cap, first_frame=first)
        self.assertEqual(cap.n, 0)
        seq, frame = grabber.wait_latest(0, timeout=0.5)
        self.assertEqual(seq, 1)
        self.assertTrue(np.array_equal(frame, first))
        frame[:] = 0  # salinan tidak boleh mengubah buffer internal
        seq_again, frame_again = grabber.wait_latest(0, timeout=0.5)
        self.assertEqual(seq_again, 1)
        self.assertEqual(int(frame_again[0, 0, 0]), 77)

    def test_stop_ends_thread_quickly(self):
        cap = _SeqCap(delay=0.005)
        grabber = CameraGrabber(cap)
        grabber.start()
        _seq, frame = grabber.wait_latest(0, timeout=1.0)
        self.assertIsNotNone(frame)
        self.assertTrue(grabber.stop(timeout=2.0))
        self.assertIsNone(grabber.error())
        last_seq, last_frame = grabber.wait_latest(0, timeout=0.05)
        self.assertIsNotNone(last_frame)
        seq_after, frame_after = grabber.wait_latest(last_seq, timeout=0.05)
        self.assertEqual(seq_after, last_seq)
        self.assertIsNone(frame_after)

    def test_read_failure_reports_error_after_limit(self):
        cap = _SeqCap(fail_from=0)
        grabber = CameraGrabber(cap, max_fails=3)
        grabber.start()
        try:
            seq, frame = grabber.wait_latest(0, timeout=2.0)
            self.assertEqual(seq, 0)
            self.assertIsNone(frame)
            self.assertEqual(grabber.error(), "Kamera berhenti mengirim gambar.")
        finally:
            grabber.stop(timeout=1.0)

    def test_read_exception_reports_error(self):
        cap = _SeqCap(error=RuntimeError("device dicabut"))
        grabber = CameraGrabber(cap)
        grabber.start()
        try:
            _, frame = grabber.wait_latest(0, timeout=2.0)
            self.assertIsNone(frame)
            error = grabber.error()
            self.assertIsNotNone(error)
            self.assertIn("Kamera berhenti mengirim gambar", error)
            self.assertIn("device dicabut", error)
        finally:
            grabber.stop(timeout=1.0)

    def test_wait_latest_times_out_without_blocking(self):
        cap = _SeqCap(delay=0.1)
        grabber = CameraGrabber(cap)
        t0 = time.perf_counter()
        seq, frame = grabber.wait_latest(0, timeout=0.05)
        elapsed = time.perf_counter() - t0
        self.assertEqual(seq, 0)
        self.assertIsNone(frame)
        self.assertLess(elapsed, 0.5)


if __name__ == "__main__":
    unittest.main()
