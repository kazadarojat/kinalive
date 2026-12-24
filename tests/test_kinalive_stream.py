"""Tes komposisi frame, perintah FFmpeg, dan streaming FLV lokal."""
from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from kinalive_stream import (  # noqa: E402
    RtmpStreamer, build_ffmpeg_command, compose_frame, find_ffmpeg,
)


class ComposeTest(unittest.TestCase):
    def test_same_even_size_passthrough(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = compose_frame(frame, (640, 480))
        self.assertIs(out, frame)

    def test_odd_size_made_even(self):
        frame = np.zeros((481, 641, 3), dtype=np.uint8)
        out = compose_frame(frame, None)
        self.assertEqual(out.shape[:2], (480, 640))

    def test_portrait_target_letterboxes_with_blur(self):
        frame = np.full((480, 640, 3), 200, dtype=np.uint8)
        out = compose_frame(frame, (720, 1280))
        self.assertEqual(out.shape[:2], (1280, 720))
        # tengah berisi frame tajam, atas hasil latar blur yang lebih gelap
        self.assertGreater(int(out[640, 360].mean()), 180)
        self.assertLess(int(out[10, 360].mean()), 160)


class CommandTest(unittest.TestCase):
    def test_command_without_audio(self):
        cmd = build_ffmpeg_command("ffmpeg", "rtmp://host/app/key", (720, 1280), 30, None, 4500)
        self.assertIn("rawvideo", cmd)
        self.assertIn("pipe:0", cmd)
        self.assertNotIn("thread_queue_size", cmd)
        self.assertNotIn("dshow", cmd)
        self.assertEqual(cmd[-2], "flv")
        self.assertEqual(cmd[-1], "rtmp://host/app/key")
        self.assertIn("libx264", cmd)
        self.assertIn("veryfast", cmd)

    def test_command_with_audio(self):
        cmd = build_ffmpeg_command("ffmpeg", "rtmp://host/app/key", (720, 1280), 30,
                                   "CABLE Output (VB-Audio Virtual Cable)", 4000)
        self.assertEqual(cmd.count("-thread_queue_size"), 1)
        pipe_idx = cmd.index("pipe:0")
        tq_idx = cmd.index("-thread_queue_size")
        self.assertGreater(tq_idx, pipe_idx)
        self.assertIn("audio=CABLE Output (VB-Audio Virtual Cable)", cmd)
        self.assertIn("aac", cmd)
        self.assertEqual(cmd.count("-map"), 2)


class StreamTest(unittest.TestCase):
    def test_local_flv_stream(self):
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            self.skipTest("ffmpeg tidak tersedia")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "out.flv"
            logs: list[str] = []
            errors: list[str] = []
            streamer = RtmpStreamer(
                target.as_posix(), (320, 180), fps=30, audio_device=None,
                bitrate_kbps=1500, log=logs.append, on_error=errors.append,
            )
            streamer.start()
            frame = np.zeros((180, 320, 3), dtype=np.uint8)
            for i in range(20):
                frame = np.full((180, 320, 3), (i * 10) % 255, dtype=np.uint8)
                streamer.offer(frame.copy())
                time.sleep(1.0 / 30.0)
            streamer.stop()
            self.assertEqual(errors, [])
            self.assertTrue(target.is_file())
            self.assertGreater(target.stat().st_size, 1000)
            self.assertGreater(streamer.status()["frames"], 5)


if __name__ == "__main__":
    unittest.main()
