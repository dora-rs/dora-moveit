"""Cartesian paths on the damped-least-squares solver, with a per-step joint-jump guard (pure, no dora)."""

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dora_moveit.ik_solver.advanced_ik_solver import IKRequest


@dataclass
class CartesianPath:
    """``trajectory``: joint waypoints, the start first; ``fraction``: completed waypoints / waypoints;
    ``reason``: "" or why the path ended early; ``max_joint_change``: largest |q - q_start| over the path (rad)."""

    trajectory: List[List[float]]
    fraction: float
    reason: str
    max_joint_change: float


def _parse_waypoint(wp) -> Optional[tuple]:
    """(position, rotation or None) of a 3, 6 or 7 value waypoint; None when malformed or not finite."""
    try:
        values = np.asarray(wp, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if values.size not in (3, 6, 7) or not np.all(np.isfinite(values)):
        return None
    if values.size == 3:
        return values, None
    if values.size == 6:
        return values[:3], Rotation.from_euler("xyz", values[3:])
    qw, qx, qy, qz = values[3:]
    if np.linalg.norm(values[3:]) < 1e-9:
        return None
    return values[:3], Rotation.from_quat([qx, qy, qz, qw])


def cartesian_path(fk, solver, start_q, waypoints, eef_step=0.01, max_joint_step_rad=0.2) -> CartesianPath:
    """Move the tool in straight steps of at most ``eef_step`` through ``waypoints``.

    A waypoint is [x, y, z] (orientation: the path's start orientation), [x, y, z, roll, pitch, yaw] or
    [x, y, z, qw, qx, qy, qz]. Orientation is interpolated at the same fraction as position. The number of steps
    of a segment comes from its position distance only (there is no angular stepping): a waypoint that only turns
    the tool is one step, which the joint-jump guard may refuse ("joint_jump"). The path ends
    early with the solver's reason when a step has no solution, or with "joint_jump" when a step changes a joint
    by more than ``max_joint_step_rad``; the failing step is not appended. A malformed waypoint anywhere in the
    list, or an ``eef_step`` or ``max_joint_step_rad`` that is not a positive number (NaN included), plans nothing
    ("bad_params"); ``max_joint_step_rad=inf`` turns the joint-jump guard off.
    """
    q = np.asarray(start_q, dtype=float)
    start = q.copy()
    trajectory = [q.tolist()]
    parsed = [_parse_waypoint(wp) for wp in waypoints]
    if not parsed or any(p is None for p in parsed) or not (eef_step > 0) or not (max_joint_step_rad > 0):
        return CartesianPath(trajectory, 0.0, "bad_params", 0.0)

    pos, rot_matrix = fk.compute_fk(q)
    pos = np.asarray(pos, dtype=float)
    rot = Rotation.from_matrix(rot_matrix)
    start_rot = rot
    completed, reason, max_change = 0, "", 0.0

    for target_pos, target_rot in parsed:
        target_rot = start_rot if target_rot is None else target_rot
        length = float(np.linalg.norm(target_pos - pos))
        steps = max(1, math.ceil(length / eef_step - 1e-9))
        slerp = Slerp([0.0, 1.0], Rotation.concatenate([rot, target_rot]))
        for i in range(1, steps + 1):
            alpha = i / steps
            qx, qy, qz, qw = slerp([alpha]).as_quat()[0]
            result = solver.solve(IKRequest(
                target_position=pos + alpha * (target_pos - pos),
                target_orientation=np.array([qw, qx, qy, qz]),
                seed_joints=q.copy(), orientation_type="quaternion"))
            if not result.success:
                reason = result.reason or "ik_no_solution"
                break
            nxt = np.asarray(result.joint_positions, dtype=float)
            if np.max(np.abs(nxt - q)) > max_joint_step_rad:
                reason = "joint_jump"
                break
            q = nxt
            trajectory.append(q.tolist())
            max_change = max(max_change, float(np.max(np.abs(q - start))))
        if reason:
            break
        completed += 1
        pos, rot = target_pos, target_rot

    return CartesianPath(trajectory, completed / len(parsed), reason, max_change)
