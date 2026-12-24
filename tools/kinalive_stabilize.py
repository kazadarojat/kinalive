"""Filter gerak untuk menstabilkan landmark wajah dan pose tubuh.

One Euro filter (Casiez dkk., CHI 2012) meredam getaran frekuensi tinggi saat
tubuh diam, tetapi tetap responsif saat bergerak karena cut-off naik mengikuti
kecepatan sinyal. Dipakai bersama FaceStabilizer dan BodyStabilizer.
"""
from __future__ import annotations

import time

import numpy as np


class OneEuroFilter:
    """Filter vektor (mis. landmark atau bbox) dengan cut-off adaptif."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.01,
                 d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None

    def reset(self) -> None:
        self._x = None
        self._dx = None
        self._t = None

    @staticmethod
    def _alpha(cutoff, dt: float):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, value, t: float | None = None) -> np.ndarray:
        x = np.asarray(value, dtype=np.float32)
        now = time.monotonic() if t is None else float(t)
        if self._x is None or self._t is None or self._x.shape != x.shape:
            self._x = x.copy()
            self._dx = np.zeros_like(x)
            self._t = now
            return self._x.copy()
        dt = now - self._t
        if dt <= 1e-4:
            return self._x.copy()
        dt = float(min(max(dt, 1e-3), 0.25))
        self._t = now
        raw_dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = self._dx * (1.0 - a_d) + raw_dx * a_d
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = self._x * (1.0 - a) + x * a
        return self._x.copy()
