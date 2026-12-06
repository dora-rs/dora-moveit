"""arm_api plan checks: the workspace box, the path check and the plan summary (pure, numpy)."""

import math
from dataclasses import dataclass
from typing import Callable, Sequence, Tuple

import numpy as np

from dora_moveit.arm_api import WORKSPACE_ENV
from dora_moveit.description.arm import Chain
from dora_moveit.trajectory_execution.timing import DEFAULT_ACCEL_TIME_S, time_parameterize

MAX_SUBDIVISIONS = 100
MIN_PIECES = 4
SEED_STEP_RAD = 0.05


@dataclass(frozen=True)
class Box:
    lo: Tuple[float, float, float]
    hi: Tuple[float, float, float]

    def contains(self, point) -> bool:
        return all(self.lo[i] <= float(point[i]) <= self.hi[i] for i in range(3))

    def as_dict(self) -> dict:
        return {"min": list(self.lo), "max": list(self.hi)}


def parse_workspace(text: str):
    """``xmin,ymin,zmin,xmax,ymax,zmax`` (metres, base frame) -> Box; empty or blank -> None."""
    if text is None or not text.strip():
        return None
    parts = [p.strip() for p in text.split(",")]
    try:
        if len(parts) != 6:
            raise ValueError("expected six comma-separated numbers")
        nums = [float(p) for p in parts]
        if not all(math.isfinite(n) for n in nums):
            raise ValueError("numbers must be finite")
        if not all(nums[i] < nums[i + 3] for i in range(3)):
            raise ValueError("each min must be below its max")
    except ValueError as exc:
        raise ValueError(f"{WORKSPACE_ENV}={text!r}: {exc} (xmin,ymin,zmin,xmax,ymax,zmax in metres)") from None
    return Box(tuple(nums[:3]), tuple(nums[3:]))


def path_inside(fk: Callable, trajectory: Sequence, box: Box, max_tool_step_m: float = 0.01) -> bool:
    """True when the tool point stays inside ``box`` at every trajectory point and at joint-space subdivisions
    chosen so consecutive checked tool points are at most ``max_tool_step_m`` apart (at most 100 checks per
    segment; the widest gap is split first). An empty trajectory is inside."""
    qs = [np.asarray(q, dtype=float) for q in trajectory]
    if not qs:
        return True
    prev = np.asarray(fk(qs[0])[0], dtype=float)
    if not box.contains(prev):
        return False
    for a, b in zip(qs, qs[1:]):
        end = np.asarray(fk(b)[0], dtype=float)
        if not box.contains(end):
            return False
        # Seed with equal joint-space pieces (a coarse guard for ends that are close in Cartesian space but
        # joined by a wide swing), then split the widest tool-point gap while checks remain.
        n0 = min(MAX_SUBDIVISIONS, max(MIN_PIECES, math.ceil(float(np.max(np.abs(b - a))) / SEED_STEP_RAD)))
        pts = [prev]
        for k in range(1, n0):
            pm = np.asarray(fk(a + (b - a) * (k / n0))[0], dtype=float)
            if not box.contains(pm):
                return False
            pts.append(pm)
        pts.append(end)
        intervals = [(k / n0, (k + 1) / n0, pts[k], pts[k + 1]) for k in range(n0)]
        for _ in range(MAX_SUBDIVISIONS - n0):
            gaps = [float(np.linalg.norm(iv[3] - iv[2])) for iv in intervals]
            worst = max(range(len(intervals)), key=gaps.__getitem__)
            if gaps[worst] <= max_tool_step_m:
                break
            t0, t1, p0, p1 = intervals.pop(worst)
            tm = (t0 + t1) / 2
            pm = np.asarray(fk(a + (b - a) * tm)[0], dtype=float)
            if not box.contains(pm):
                return False
            intervals += [(t0, tm, p0, pm), (tm, t1, pm, p1)]
        prev = end
    return True


def chain_limits(chain: Chain, velocity_scale: float = 0.5, accel_scale: float = 0.5):
    """v_max, a_max of one chain at the executor's default scales."""
    v = np.array([j.velocity * velocity_scale for j in chain.joints], dtype=float)
    a = np.array([(j.acceleration if j.acceleration is not None else j.velocity / DEFAULT_ACCEL_TIME_S)
                  * accel_scale for j in chain.joints], dtype=float)
    return v, a


def plan_summary(trajectory: Sequence, v_max, a_max) -> dict:
    """Summary of a trajectory of at least one point (ValueError for none)."""
    if len(trajectory) == 0:
        raise ValueError("a trajectory needs at least one point")
    wp = np.asarray(trajectory, dtype=float)
    return {
        "duration_s": round(time_parameterize(wp, v_max, a_max).duration, 3),
        "points": int(len(wp)),
        "max_joint_change_rad": float(np.max(np.abs(wp - wp[0]))),
        "final_joints": [float(x) for x in wp[-1]],
    }
