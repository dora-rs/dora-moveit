"""An ideal arm for the reference stand-ins: first-order tracking with speed and acceleration limits."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np


class SimArm:
    """``n`` joints that move toward a target with time constant ``tau``.

    Speed never exceeds ``v_max``; the speed changes by at most ``v_max / tau`` per second. With no target the
    arm brakes to a standstill and stays there. Long steps are split so that each part is at most ``tau / 4``.
    """

    def __init__(self, n: int, v_max: np.ndarray, q0: np.ndarray, tau: float = 0.05):
        self.v_max = np.broadcast_to(np.asarray(v_max, dtype=float), (n,)).copy()
        self.q = np.asarray(q0, dtype=float).reshape(n).copy()
        self.v = np.zeros(n)
        self.tau = float(tau)
        self.a_max = self.v_max / self.tau

    def step(self, target: Optional[np.ndarray], dt: float) -> Tuple[np.ndarray, np.ndarray]:
        if dt > 0:
            parts = max(1, math.ceil(dt / (self.tau / 4)))
            h = dt / parts
            for _ in range(parts):
                self._step(target, h)
        return self.q.copy(), self.v.copy()

    def _step(self, target: Optional[np.ndarray], h: float) -> None:
        if target is None:
            v_des = np.zeros_like(self.v)
        else:
            v_des = np.clip((np.asarray(target, dtype=float) - self.q) / self.tau, -self.v_max, self.v_max)
        dv = np.clip(v_des - self.v, -self.a_max * h, self.a_max * h)
        self.v = np.clip(self.v + dv, -self.v_max, self.v_max)
        self.q = self.q + self.v * h
