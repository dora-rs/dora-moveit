"""Damped least squares IK on the core's forward kinematics: the tool holds (or matches) its orientation.

Chains of six or more joints solve the position and the orientation together (6-D damped least squares) and succeed
only when both are met. Shorter chains solve the position first and match the orientation with the joints the
position leaves free (best effort, reported); they succeed on the position alone. A request without an orientation
keeps the seed's. The solve starts from the seed clamped into the joint limits and moves in capped steps that are
clamped into the limits, so a solution stays near the seed and never leaves the limits. A solve stops early once
the error it reduces (position and orientation, or the position alone on shorter chains) stops improving. A failed
solve is tried again without the limits: the failure is ik_limits if that converges (the limits are what prevented
a solution), ik_no_solution if not.
"""

from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from dora_moveit.config import load_config
from dora_moveit.ik_solver.advanced_ik_solver import ForwardKinematics, IKRequest, IKResult

MAX_ITERATIONS = 300
DAMPING = 0.01  # lambda of the damped pseudo-inverses
MAX_STEP_RAD = 0.1  # largest change of any joint in one iteration
JACOBIAN_DELTA = 1e-6  # rad, the numeric Jacobian's step
NULL_SPACE_TOLERANCE = 1e-6  # singular values of the position Jacobian below this span its null space
STALL_ITERATIONS = 30  # a solve stops when its error has not improved for this many iterations
STALL_FRACTION = 0.01  # improving: going below the best error so far by at least this fraction of it
ORIENTATION_LENGTHS = {"quaternion": 4, "rpy": 3}


def target_rotation(request: IKRequest, seed_rotation: np.ndarray) -> np.ndarray:
    """The requested tool rotation (3x3): the seed's when the request gives none.

    ``quaternion`` is [qw, qx, qy, qz]; ``rpy`` is [roll, pitch, yaw] as Rz(yaw) @ Ry(pitch) @ Rx(roll), the
    convention of the link ``rpy`` in ForwardKinematics.
    """
    if request.target_orientation is None:
        return np.asarray(seed_rotation, dtype=float)
    o = np.asarray(request.target_orientation, dtype=float).ravel()
    if request.orientation_type == "quaternion":
        qw, qx, qy, qz = o
        return Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    if request.orientation_type == "rpy":
        return Rotation.from_euler("xyz", o).as_matrix()
    raise ValueError(f"unknown orientation_type {request.orientation_type!r}")


def _rotvec(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(R).as_rotvec()


def _damped_pinv(J: np.ndarray) -> np.ndarray:
    """J^T (J J^T + lambda^2 I)^-1."""
    return J.T @ np.linalg.inv(J @ J.T + DAMPING ** 2 * np.eye(J.shape[0]))


def _null_space(J: np.ndarray) -> np.ndarray:
    """The projector onto the null space of J (exact, so a step in it leaves J's task alone to first order)."""
    _, s, vt = np.linalg.svd(J)
    row_space = vt[:int(np.sum(s > NULL_SPACE_TOLERANCE))]
    return np.eye(J.shape[1]) - row_space.T @ row_space


def _finite_vector(value, length: int) -> Optional[np.ndarray]:
    """``value`` as a float vector of ``length`` finite numbers, or None."""
    try:
        v = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if v.size != length or not np.all(np.isfinite(v)):
        return None
    return v


class DLSIKSolver:
    """Damped least squares IK that keeps the tool orientation and stays near the seed (see the module notes).

    ``solve`` returns IKResult with ``error`` the position error (m), ``orientation_error`` the angle (rad) of
    R_goal @ R^T, ``iterations`` the steps taken and ``reason`` "" on success, else "bad_request" (refused without
    iterating: a target, seed or orientation that is not the right number of finite values), "ik_limits" (the same
    solve without the joint limits converges) or "ik_no_solution". A failed result still holds joints inside the
    limits.
    """

    def __init__(self, config=None):
        if config is None:
            config = load_config()
        self.fk = ForwardKinematics(config=config)
        self.num_joints = config.NUM_JOINTS
        self.joint_limits_lower = np.asarray(config.JOINT_LOWER_LIMITS, dtype=float)
        self.joint_limits_upper = np.asarray(config.JOINT_UPPER_LIMITS, dtype=float)
        self._safe_config = np.asarray(config.SAFE_CONFIG, dtype=float)
        self.position_tolerance = 1e-3
        self.orientation_tolerance = np.radians(0.5)
        self.full_orientation = config.NUM_JOINTS >= 6

    def solve(self, request: IKRequest) -> IKResult:
        target = _finite_vector(request.target_position, 3)
        seed = (self._safe_config if request.seed_joints is None
                else _finite_vector(request.seed_joints, self.num_joints))
        problem = self._request_problem(request, target, seed)
        if problem:
            fallback = self._safe_config if seed is None else seed
            return IKResult(success=False, joint_positions=self._clamp(fallback), error=float("inf"), iterations=0,
                            message=f"DLS IK refused the request: {problem}", orientation_error=float("inf"),
                            reason="bad_request")

        q0 = self._clamp(seed)
        R_goal = target_rotation(request, self.fk.compute_fk(q0)[1])
        q, position_error, orientation_error, iterations = self._iterate(q0, target, R_goal, clamp=True)
        if self._converged(position_error, orientation_error):
            reason = ""
        else:  # ik_limits only when the limits are what prevented a solution: without them it converges
            _, unclamped_position_error, unclamped_orientation_error, _ = self._iterate(q0, target, R_goal, False)
            reason = ("ik_limits" if self._converged(unclamped_position_error, unclamped_orientation_error)
                      else "ik_no_solution")
        return self._result(q, position_error, orientation_error, iterations, reason)

    def _iterate(self, q: np.ndarray, target: np.ndarray, R_goal: np.ndarray, clamp: bool):
        """Damped least squares steps from q: (q, position error, orientation error, steps taken)."""
        orient = True  # short chains: the step also matches the orientation, in the position's null space
        previous_position_error = best_error = np.inf
        last_improvement = 0
        for iteration in range(MAX_ITERATIONS + 1):
            p, R = self.fk.compute_fk(q)
            e_p, e_r = target - p, _rotvec(R_goal @ R.T)
            position_error, orientation_error = float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
            if self._converged(position_error, orientation_error) or iteration == MAX_ITERATIONS:
                break
            task_error = np.hypot(position_error, orientation_error) if self.full_orientation else position_error
            if task_error < best_error * (1.0 - STALL_FRACTION):
                best_error, last_improvement = task_error, iteration
            elif iteration - last_improvement >= STALL_ITERATIONS:
                break  # stalled
            if not self.full_orientation and (position_error >= previous_position_error
                                              or iteration == MAX_ITERATIONS // 2):
                orient = False  # it no longer lets the position converge: finish on the position alone
            previous_position_error = position_error
            dq = self._step(self._jacobian(q, p, R), e_p, e_r, orient)
            dq *= min(1.0, MAX_STEP_RAD / max(float(np.max(np.abs(dq))), 1e-12))
            q = self._clamp(q + dq) if clamp else q + dq
        return q, position_error, orientation_error, iteration

    def _request_problem(self, request: IKRequest, target, seed) -> str:
        if target is None:
            return "target_position must be 3 finite numbers"
        if seed is None:
            return f"seed_joints must be {self.num_joints} finite numbers"
        if request.target_orientation is not None:
            length = ORIENTATION_LENGTHS.get(request.orientation_type)
            if length is None:
                return f"orientation_type must be one of {sorted(ORIENTATION_LENGTHS)}"
            orientation = _finite_vector(request.target_orientation, length)
            if orientation is None:
                return f"target_orientation ({request.orientation_type}) must be {length} finite numbers"
            if request.orientation_type == "quaternion" and np.linalg.norm(orientation) < 1e-9:
                return "target_orientation is a zero quaternion"
        return ""

    def _converged(self, position_error: float, orientation_error: float) -> bool:
        return position_error <= self.position_tolerance and (
            not self.full_orientation or orientation_error <= self.orientation_tolerance)

    def _clamp(self, q: np.ndarray) -> np.ndarray:
        return np.clip(q, self.joint_limits_lower, self.joint_limits_upper)

    def _jacobian(self, q: np.ndarray, p: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Numeric 6 x n Jacobian: position rows, then rotation rows (base-frame rotation vectors)."""
        J = np.empty((6, self.num_joints))
        for i in range(self.num_joints):
            q_i = q.copy()
            q_i[i] += JACOBIAN_DELTA
            p_i, R_i = self.fk.compute_fk(q_i)
            J[:3, i] = (p_i - p) / JACOBIAN_DELTA
            J[3:, i] = _rotvec(R_i @ R.T) / JACOBIAN_DELTA
        return J

    def _step(self, J: np.ndarray, e_p: np.ndarray, e_r: np.ndarray, orient: bool) -> np.ndarray:
        if self.full_orientation:
            return _damped_pinv(J) @ np.concatenate([e_p, e_r])
        Jp, Jr = J[:3], J[3:]
        dq = _damped_pinv(Jp) @ e_p
        if orient:
            N = _null_space(Jp)
            dq = dq + N @ _damped_pinv(Jr @ N) @ (e_r - Jr @ dq)
        return dq

    def _result(self, q: np.ndarray, position_error: float, orientation_error: float, iterations: int,
                reason: str) -> IKResult:
        outcome = f"failed ({reason})" if reason else "converged"
        message = (f"DLS IK {outcome}: position error {position_error * 1000:.2f} mm, "
                   f"orientation error {np.degrees(orientation_error):.2f} deg, {iterations} iterations")
        return IKResult(success=not reason, joint_positions=q, error=position_error, iterations=iterations,
                        message=message, orientation_error=orientation_error, reason=reason)
