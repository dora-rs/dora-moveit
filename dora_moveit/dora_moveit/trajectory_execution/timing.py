"""Time parameterization: planner waypoints -> timed path within velocity/acceleration limits.

Joint coordinates are scaled by v_max, so a path parameter s (cumulative infinity-norm distance in
the scaled space) with s_dot <= 1 keeps every joint within its velocity limit. Within a segment
|q_ddot_j| <= v_max_j * |s_ddot|, so |s_ddot| <= alpha = min_j(a_max_j / v_max_j) respects the
acceleration limits. Interior waypoints get a corner speed limit; the ends are at rest.
"""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from dora_moveit.description.arm import ArmDescription

DEFAULT_ACCEL_TIME_S = 0.5  # joints without a declared acceleration: 0 to full speed in this time
_DUP_TOL = 1e-9


def limits_from_description(
    desc: ArmDescription, velocity_scale: float, accel_scale: float
) -> Tuple[np.ndarray, np.ndarray]:
    """v_max, a_max over all chains (description order), scaled by the given factors in (0, 1]."""
    for name, scale in (("velocity_scale", velocity_scale), ("accel_scale", accel_scale)):
        if not (0.0 < scale <= 1.0):
            raise ValueError(f"{name} must be in (0, 1], got {scale}")
    v, a = [], []
    for chain in desc.chains:
        for joint in chain.joints:
            accel = joint.acceleration if joint.acceleration is not None else joint.velocity / DEFAULT_ACCEL_TIME_S
            v.append(joint.velocity * velocity_scale)
            a.append(accel * accel_scale)
    return np.array(v, dtype=float), np.array(a, dtype=float)


@dataclass
class _Segment:
    t0: float
    length: float  # in s
    v0: float
    vp: float
    alpha: float
    t_acc: float
    t_cruise: float
    t_dec: float

    def s_at(self, tau: float) -> float:
        a = self.alpha
        if tau <= self.t_acc:
            return self.v0 * tau + 0.5 * a * tau * tau
        s_acc = self.v0 * self.t_acc + 0.5 * a * self.t_acc**2
        tau -= self.t_acc
        if tau <= self.t_cruise:
            return s_acc + self.vp * tau
        s_cruise = s_acc + self.vp * self.t_cruise
        tau = min(tau - self.t_cruise, self.t_dec)
        return s_cruise + self.vp * tau - 0.5 * a * tau * tau


@dataclass
class TimedPath:
    waypoints: np.ndarray
    times: np.ndarray  # arrival time at each waypoint
    duration: float
    _segments: List[_Segment] = None

    def sample(self, t: float) -> np.ndarray:
        if t <= 0.0 or self.duration <= 0.0 or not self._segments:
            return self.waypoints[0].copy()
        if t >= self.duration:
            return self.waypoints[-1].copy()
        k = int(np.searchsorted(self.times, t, side="right")) - 1
        k = min(max(k, 0), len(self._segments) - 1)
        seg = self._segments[k]
        frac = min(max(seg.s_at(t - seg.t0) / seg.length, 0.0), 1.0)
        return self.waypoints[k] + frac * (self.waypoints[k + 1] - self.waypoints[k])


def time_parameterize(
    waypoints: np.ndarray, v_max: np.ndarray, a_max: np.ndarray, corner_dt: float = 0.02
) -> TimedPath:
    wp = np.asarray(waypoints, dtype=float)
    v_max = np.asarray(v_max, dtype=float)
    a_max = np.asarray(a_max, dtype=float)
    if wp.ndim != 2 or len(wp) == 0:
        raise ValueError("waypoints must be a non-empty (N, n_joints) array")
    if wp.shape[1] == 0 or v_max.shape != (wp.shape[1],) or a_max.shape != (wp.shape[1],):
        raise ValueError(
            f"waypoints have {wp.shape[1]} joints but v_max has shape {v_max.shape}, a_max {a_max.shape}"
        )
    if not np.all(np.isfinite(wp)):
        raise ValueError("waypoints must be finite")
    if not (np.all(np.isfinite(v_max)) and np.all(np.isfinite(a_max))):
        raise ValueError("v_max and a_max must be finite")
    if np.any(v_max <= 0) or np.any(a_max <= 0):
        raise ValueError("v_max and a_max must be positive")
    if not (np.isfinite(corner_dt) and corner_dt > 0):
        raise ValueError("corner_dt must be finite and > 0")

    keep = [0]
    for i in range(1, len(wp)):
        if np.max(np.abs(wp[i] - wp[keep[-1]])) >= _DUP_TOL:
            keep.append(i)
    wp = wp[keep]
    if len(wp) < 2:
        return TimedPath(wp, np.zeros(len(wp)), 0.0, [])

    x = wp / v_max
    d = np.diff(x, axis=0)
    lengths = np.max(np.abs(d), axis=1)
    u = d / lengths[:, None]
    alpha = float(np.min(a_max / v_max))
    n = len(wp)

    # Speed caps at the waypoints: rest at the ends, corner limit inside.
    cap = np.ones(n)
    cap[0] = cap[-1] = 0.0
    for k in range(1, n - 1):
        du = np.abs(u[k] - u[k - 1])
        moving = du > 0
        if np.any(moving):
            cap[k] = min(1.0, float(np.min(a_max[moving] * corner_dt / (v_max[moving] * du[moving]))))
    for k in range(n - 1):
        cap[k + 1] = min(cap[k + 1], np.sqrt(cap[k] ** 2 + 2 * alpha * lengths[k]))
    for k in range(n - 2, -1, -1):
        cap[k] = min(cap[k], np.sqrt(cap[k + 1] ** 2 + 2 * alpha * lengths[k]))

    segments: List[_Segment] = []
    times = np.zeros(n)
    t = 0.0
    for k in range(n - 1):
        L, v0, v1 = float(lengths[k]), float(cap[k]), float(cap[k + 1])
        vp = np.sqrt((2 * alpha * L + v0**2 + v1**2) / 2)  # triangle peak
        t_cruise = 0.0
        if vp > 1.0:
            vp = 1.0
            t_cruise = (L - (vp**2 - v0**2) / (2 * alpha) - (vp**2 - v1**2) / (2 * alpha)) / vp
        vp = max(vp, v0, v1)
        seg = _Segment(t, L, v0, vp, alpha, (vp - v0) / alpha, max(t_cruise, 0.0), (vp - v1) / alpha)
        t += seg.t_acc + seg.t_cruise + seg.t_dec
        times[k + 1] = t
        segments.append(seg)
    return TimedPath(wp, times, float(t), segments)
