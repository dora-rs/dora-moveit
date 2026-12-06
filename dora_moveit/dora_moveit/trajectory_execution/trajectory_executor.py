#!/usr/bin/env python3
"""Trajectory executor: planned waypoints -> an arm adapter that keeps the arm controller contract 1.x.

The executor addresses joints by chain and joint name (from the arm description), times the planner's waypoints
within the description's velocity and acceleration limits, starts from the measured position, and reports an
execution as ``succeeded`` only after the measured position has stayed at the goal (docs/ARM_CONTROLLER_CONTRACT.md).
A start reading at most ``start_limit_tolerance`` outside a joint limit (an arm resting on its hard stop) is
clamped to it, and so are waypoints within that tolerance past the same limit of the same joint (a plan
interpolated from that reading); further out, or past any other limit, the execution fails.
It sends nothing until the first trajectory arrives.

Inputs: ``trajectory``, ``cartesian_trajectory`` (float32 waypoints, metadata ``num_waypoints``, ``num_joints``
and optionally ``request_id`` (int) and ``execute`` (bool, default true); the chains concatenated in description
order), ``arm_joint_state``, ``arm_status``, ``halt`` (``{"reason"}``, optionally with ``cancel_through``: an int,
every request id up to it is cancelled and never runs), ``tick``. A trajectory with ``execute`` false is a plan
only and is ignored.
Outputs: ``setpoint_out`` (setpoint mode, every tick while running) or ``trajectory_out`` (trajectory mode, once
per execution), and ``execution_status`` (every tick; its ``request_id`` is that of the trajectory last accepted
for execution, null before any or when it had none).

Environment: ROBOT_DESCRIPTION (required), ARM_CONTROLLER_MODE, ARM_CONTROLLER_TIMING, EXEC_VELOCITY_SCALE,
EXEC_ACCEL_SCALE, ARRIVAL_TOLERANCE, ARRIVAL_TIMEOUT_S, SETPOINT_EXPIRY_S, START_LIMIT_TOLERANCE
(see ``ExecutorConfig.from_env``).

Times: every ``now`` is the process's monotonic clock; message stamps are the sender's wall clock and are never
compared with it. Feedback freshness is the time the state was received.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pyarrow as pa

from dora_moveit.controller.messages import (
    DEFAULTS,
    MODES,
    SETPOINT_EXPIRY_MAX_S,
    TIMINGS,
    ArmStatus,
    ChainTarget,
    ContractError,
    JointState,
    Setpoint,
    Trajectory,
    TrajPoint,
    chain_spec,
    decode_state,
    decode_status,
    encode,
    order_by_description,
)
from dora_moveit.trajectory_execution.timing import TimedPath, limits_from_description, time_parameterize

ACTIVE = ("accepted", "running")
WAYPOINT_LIMIT_EPS = 1e-6  # float32 rounding: how far a waypoint may pass a limit the measured start is not past
_SETTLE_EPS = 1e-9


@dataclass(frozen=True)
class ExecutorConfig:
    mode: str  # "setpoint" | "trajectory"
    timing: str  # trajectory mode: "exact" | "controller"
    velocity_scale: float
    accel_scale: float
    arrival_tolerance: float
    arrival_settle_s: float
    arrival_timeout_s: float
    setpoint_expiry_s: float
    start_limit_tolerance: float
    feedback_timeout_s: float = 0.5
    sample_dt: float = 0.05

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"ARM_CONTROLLER_MODE={self.mode!r} is not one of {list(MODES)}")
        if self.timing not in TIMINGS:
            raise ValueError(f"ARM_CONTROLLER_TIMING={self.timing!r} is not one of {list(TIMINGS)}")
        for name in ("velocity_scale", "accel_scale"):
            v = getattr(self, name)
            if not (0.0 < v <= 1.0):
                raise ValueError(f"{name} must be in (0, 1], got {v}")
        for name in ("arrival_tolerance", "arrival_timeout_s", "setpoint_expiry_s", "feedback_timeout_s",
                     "sample_dt"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be finite and > 0, got {v}")
        if self.setpoint_expiry_s > SETPOINT_EXPIRY_MAX_S:
            raise ValueError(f"setpoint_expiry_s (SETPOINT_EXPIRY_S) must be at most {SETPOINT_EXPIRY_MAX_S} s "
                             f"(the contract's longest setpoint lifetime), got {self.setpoint_expiry_s}")
        for name in ("arrival_settle_s", "start_limit_tolerance"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0):
                raise ValueError(f"{name} must be finite and >= 0, got {v}")

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "ExecutorConfig":
        def num(var: str, default: float) -> float:
            raw = env.get(var)
            if raw is None or raw.strip() == "":
                return float(default)
            try:
                return float(raw)
            except ValueError:
                raise ValueError(f"{var}={raw!r} is not a number") from None

        if env.get("EXEC_INTERP_SPEED") is not None:
            print("[Executor] warning: EXEC_INTERP_SPEED is obsolete since A2 and ignored; trajectories are timed "
                  "from the arm description's limits (EXEC_VELOCITY_SCALE, EXEC_ACCEL_SCALE)", file=sys.stderr)
        return cls(
            mode=(env.get("ARM_CONTROLLER_MODE") or "setpoint").strip(),
            timing=(env.get("ARM_CONTROLLER_TIMING") or "exact").strip(),
            velocity_scale=num("EXEC_VELOCITY_SCALE", 0.5),
            accel_scale=num("EXEC_ACCEL_SCALE", 0.5),
            arrival_tolerance=num("ARRIVAL_TOLERANCE", DEFAULTS.arrival_tolerance),
            arrival_settle_s=DEFAULTS.arrival_settle_s,
            arrival_timeout_s=num("ARRIVAL_TIMEOUT_S", DEFAULTS.arrival_timeout_s),
            setpoint_expiry_s=num("SETPOINT_EXPIRY_S", DEFAULTS.setpoint_expiry_s),
            start_limit_tolerance=num("START_LIMIT_TOLERANCE", DEFAULTS.start_limit_tolerance),
        )


class TrajectoryExecutor:
    """The executor's logic, without dora: ``on_*`` feed it, ``tick`` returns ``(port, message)`` pairs.

    ``spec`` is chain name -> joint names (description order); ``lower``, ``upper``, ``v_max``, ``a_max`` are
    arrays over all joints, the chains concatenated in ``spec`` order.
    """

    def __init__(self, spec: Dict[str, Tuple[str, ...]], lower: np.ndarray, upper: np.ndarray, v_max, a_max,
                 cfg: ExecutorConfig):
        self.spec = {c: tuple(names) for c, names in spec.items()}
        self._labels = [f"{c}.{n}" for c, names in self.spec.items() for n in names]
        self.n = len(self._labels)
        self._slices: Dict[str, slice] = {}
        i = 0
        for c, names in self.spec.items():
            self._slices[c] = slice(i, i + len(names))
            i += len(names)
        arrays = {}
        for name, arr in (("lower", lower), ("upper", upper), ("v_max", v_max), ("a_max", a_max)):
            arr = np.asarray(arr, dtype=float)
            if arr.shape != (self.n,):
                raise ValueError(f"{name} has shape {arr.shape}, expected ({self.n},) for joints {self._labels}")
            arrays[name] = arr
        self.lower, self.upper = arrays["lower"], arrays["upper"]
        self.v_max, self.a_max = arrays["v_max"], arrays["a_max"]
        self.cfg = cfg

        self._q: Optional[np.ndarray] = None  # latest measured position (all chains)
        self._q_at: Optional[float] = None  # when it was received
        self._state_error: Optional[str] = None

        self._count = 0
        self._id: Optional[str] = None
        self._state = "idle"
        self._reason = ""
        self._hash: Optional[int] = None
        self._request_id: Optional[int] = None  # of the trajectory last accepted for execution
        self._cancel_through = -1  # request ids up to this one are cancelled; only grows
        self._path: Optional[TimedPath] = None
        self._t0: Optional[float] = None
        self._t = 0.0
        self._seq = 0
        self._settle_since: Optional[float] = None
        self._traj_sent = False

    @classmethod
    def from_description(cls, desc, cfg: ExecutorConfig) -> "TrajectoryExecutor":
        lower = np.array([j.lower for c in desc.chains for j in c.joints], dtype=float)
        upper = np.array([j.upper for c in desc.chains for j in c.joints], dtype=float)
        v_max, a_max = limits_from_description(desc, cfg.velocity_scale, cfg.accel_scale)
        return cls(chain_spec(desc), lower, upper, v_max, a_max, cfg)

    @property
    def plan_duration(self) -> float:
        """Duration of the current timed path in s; 0.0 when there is none."""
        return float(self._path.duration) if self._path is not None else 0.0

    # ------------------------------------------------------------ inputs

    def on_state(self, js: JointState, now: float) -> None:
        try:
            per_chain = order_by_description(js.chains, self.spec)
        except ContractError as exc:
            self.note_state_error(str(exc))
            return
        q = np.concatenate([per_chain[c] for c in self.spec])
        if not np.all(np.isfinite(q)):
            self.note_state_error("non-finite position")
            return
        self._state_error = None
        self._q, self._q_at = q, now

    def on_trajectory(self, flat: np.ndarray, num_waypoints: int, num_joints: int, now: float,
                      request_id: Optional[int] = None, execute: bool = True) -> None:
        if not execute:
            print(f"[Executor] trajectory (request {request_id}) is a plan only; not executed")
            return
        if request_id is not None and request_id <= self._cancel_through:
            print(f"[Executor] trajectory (request {request_id}) was cancelled; not executed")
            return
        arr = np.asarray(flat, dtype=float).ravel()
        h = hash((arr.tobytes(), int(num_waypoints), int(num_joints)))
        if self._state in ACTIVE and h == self._hash:
            return  # the same trajectory again while it runs
        self._begin(h, request_id)

        if num_joints != self.n or num_waypoints < 1 or arr.size != num_waypoints * num_joints:
            return self._end("failed", f"bad_trajectory:{num_waypoints}x{num_joints} waypoints, "
                                       f"{arr.size} values, arm has {self.n} joints")
        wps = arr.reshape(num_waypoints, num_joints)
        if not np.all(np.isfinite(wps)):
            return self._end("failed", "bad_trajectory:non_finite")
        if not self._feedback_fresh(now):
            return self._end("failed", "no_feedback")

        # Start from the measured position, not the planner's first waypoint. A reading a little outside a limit
        # (an arm resting on its hard stop) is clamped; further out, nothing is sent. A planner that interpolates
        # from such a reading puts its first waypoints past that limit too, so for that joint and that side only,
        # waypoints get the same tolerance; every other joint and side keeps the strict check.
        start = self._q
        excess = np.maximum(self.lower - start, start - self.upper)
        if np.any(excess > self.cfg.start_limit_tolerance):
            return self._end("failed", f"start_out_of_limits:{self._labels[int(np.argmax(excess))]}")
        tol = max(self.cfg.start_limit_tolerance, WAYPOINT_LIMIT_EPS)
        tol_lower = np.where(start < self.lower, tol, WAYPOINT_LIMIT_EPS)
        tol_upper = np.where(start > self.upper, tol, WAYPOINT_LIMIT_EPS)
        start = np.clip(start, self.lower, self.upper)

        rest = wps[1:] if len(wps) > 1 else wps
        if np.any(rest < self.lower - tol_lower) or np.any(rest > self.upper + tol_upper):
            return self._end("failed", "waypoint_out_of_limits")
        rest = np.clip(rest, self.lower, self.upper)

        try:
            self._path = time_parameterize(np.vstack([start, rest]), self.v_max, self.a_max)
        except ValueError as exc:
            return self._end("failed", f"bad_trajectory:{exc}")
        self._state = "accepted"
        print(f"[Executor] {self._id} accepted: {len(self._path.waypoints)} waypoints, "
              f"{self._path.duration:.2f} s ({self.cfg.mode} mode)")

    def on_halt(self, reason: str, now: float, cancel_through: Optional[int] = None) -> None:
        if cancel_through is not None:
            self._cancel_through = max(self._cancel_through, cancel_through)
        if self._state in ACTIVE:
            self._end("stopped", reason)

    def on_arm_status(self, st: ArmStatus, now: float) -> None:
        if self._state not in ACTIVE:
            return
        if st.estop is not None:
            return self._end("failed", f"estop:{st.estop.reason}")
        x = st.execution
        if self.cfg.mode != "trajectory" or x is None or x.id != self._id:
            return
        # The controller's report is a hint: "succeeded" still waits for the measured arrival here.
        reason = f"controller:{x.state}" + (f":{x.reason}" if x.reason else "")
        if x.state == "failed":
            self._end("failed", reason)
        elif x.state in ("stopped", "cancelled"):
            self._end("stopped", reason)

    # ------------------------------------------------------------ tick

    def tick(self, now: float) -> List[Tuple[str, object]]:
        out: List[Tuple[str, object]] = []
        if self._state in ACTIVE and not self._feedback_fresh(now):
            self._end("failed", "no_feedback")
        if self._state == "accepted":
            self._state, self._t0 = "running", now
        if self._state == "running":
            self._t = max(0.0, now - self._t0)
            self._check_arrival(now)
        if self._state == "running":
            if self.cfg.mode == "setpoint":
                self._seq += 1
                out.append(("setpoint_out", Setpoint(self._seq, self.cfg.setpoint_expiry_s,
                                                     self._targets(self._path.sample(self._t)))))
            elif not self._traj_sent:
                self._traj_sent = True
                out.append(("trajectory_out", self._trajectory_message()))
        out.append(("execution_status", self.status()))
        return out

    def status(self) -> dict:
        path = self._path
        if path is None:
            current, total, progress = 0, 0, 0.0
        else:
            total = len(path.waypoints)
            current = min(int(np.searchsorted(path.times, self._t, side="right")), total - 1)
            if self._t0 is None:
                progress = 0.0
            elif path.duration <= 0.0:
                progress = 1.0
            else:
                progress = min(1.0, self._t / path.duration)
        return {
            "is_executing": self._state in ACTIVE,
            "execution_count": self._count,
            "request_id": self._request_id,
            "current_waypoint": current,
            "total_waypoints": total,
            "progress": progress,
            "id": self._id,
            "state": self._state,
            "reason": self._reason,
            "success": self._state == "succeeded",
        }

    # ------------------------------------------------------------ internals

    def _begin(self, h: int, request_id: Optional[int]) -> None:
        if self._state in ACTIVE:
            print(f"[Executor] {self._id} replaced by a new trajectory")
        self._count += 1
        self._request_id = request_id
        self._id = f"exec-{self._count}"
        self._state, self._reason, self._hash = "idle", "", h
        self._path, self._t0, self._t = None, None, 0.0
        self._settle_since, self._traj_sent = None, False

    def _end(self, state: str, reason: str) -> None:
        self._state, self._reason = state, reason
        print(f"[Executor] {self._id} {state}" + (f": {reason}" if reason else ""))

    def _feedback_fresh(self, now: float) -> bool:
        return self._q_at is not None and now - self._q_at <= self.cfg.feedback_timeout_s

    def note_state_error(self, text: str) -> None:
        if text != self._state_error:
            print(f"[Executor] arm_joint_state ignored: {text}")
        self._state_error = text

    def _check_arrival(self, now: float) -> None:
        path = self._path
        if self._t < path.duration:
            self._settle_since = None
            return
        err = np.abs(self._q - path.waypoints[-1])
        if np.all(err < self.cfg.arrival_tolerance):
            if self._settle_since is None:
                self._settle_since = now
            if now - self._settle_since >= self.cfg.arrival_settle_s - _SETTLE_EPS:
                return self._end("succeeded", "")
        else:
            self._settle_since = None
        if self._t > path.duration + self.cfg.arrival_timeout_s:
            k = int(np.argmax(err))
            self._end("failed", f"not_arrived:{self._labels[k]}={err[k]:.3f}")

    def _targets(self, q: np.ndarray) -> Dict[str, ChainTarget]:
        return {c: ChainTarget(names, tuple(float(v) for v in q[self._slices[c]])) for c, names in self.spec.items()}

    def _point(self, t: float, q: np.ndarray) -> TrajPoint:
        return TrajPoint(float(t), {c: tuple(float(v) for v in q[self._slices[c]]) for c in self.spec})

    def _trajectory_message(self) -> Trajectory:
        path = self._path
        if self.cfg.timing == "exact":
            dt, d = self.cfg.sample_dt, path.duration
            ts = [k * dt for k in range(int(d / dt) + 1) if k * dt < d - 1e-9] + [d]
            points = tuple(self._point(t, path.sample(t)) for t in ts)
        else:  # controller: the waypoints; their times are a reference only
            points = tuple(self._point(t, q) for t, q in zip(path.times, path.waypoints))
        return Trajectory(id=self._id, timing=self.cfg.timing, goal_tolerance=self.cfg.arrival_tolerance,
                          goal_time_tolerance=self.cfg.arrival_timeout_s, chains=dict(self.spec), points=points)


# ---------------------------------------------------------------- dora node


def _json_array(obj) -> pa.Array:
    return pa.array(list(json.dumps(obj).encode("utf-8")), type=pa.uint8())


def _halt_reason(value) -> str:
    """The reason of a ``halt`` message (``{"reason": str}``). Never raises: any halt message halts."""
    try:
        d = json.loads(bytes(value.to_pylist()).decode("utf-8"))
        if isinstance(d, dict) and isinstance(d.get("reason"), str) and d["reason"]:
            return d["reason"]
    except Exception:  # noqa: BLE001 - a malformed halt still halts
        pass
    return "halt"


def _halt_cancel(value) -> Optional[int]:
    """The ``cancel_through`` of a ``halt`` message (an int >= 0), else None. Never raises."""
    try:
        d = json.loads(bytes(value.to_pylist()).decode("utf-8"))
        c = d.get("cancel_through") if isinstance(d, dict) else None
        if isinstance(c, int) and not isinstance(c, bool) and c >= 0:
            return c
    except Exception:  # noqa: BLE001 - a malformed halt still halts
        pass
    return None


def _meta_int(metadata: Mapping, key: str, default: int) -> int:
    try:
        return int(metadata.get(key, default))
    except (TypeError, ValueError):
        return default


def handle_event(node, executor: TrajectoryExecutor, event: dict, now: float) -> None:
    """One dora INPUT event; outputs go through ``node.send_output``."""
    input_id = event["id"]
    if input_id in ("trajectory", "cartesian_trajectory"):
        flat = np.asarray(event["value"].to_numpy(zero_copy_only=False), dtype=float)
        metadata = event.get("metadata") or {}
        num_joints = _meta_int(metadata, "num_joints", executor.n)
        num_waypoints = _meta_int(metadata, "num_waypoints", len(flat) // max(num_joints, 1))
        request_id = metadata.get("request_id")
        if isinstance(request_id, bool) or not isinstance(request_id, int):
            request_id = None
        execute = metadata.get("execute", True) is not False
        executor.on_trajectory(flat, num_waypoints, num_joints, now, request_id, execute)
    elif input_id == "arm_joint_state":
        try:
            executor.on_state(decode_state(event["value"]), now)
        except ContractError as exc:
            executor.note_state_error(str(exc))
    elif input_id == "arm_status":
        try:
            executor.on_arm_status(decode_status(event["value"]), now)
        except ContractError as exc:
            print(f"[Executor] arm_status ignored: {exc}")
    elif input_id == "halt":
        executor.on_halt(_halt_reason(event["value"]), now, _halt_cancel(event["value"]))
    elif input_id == "tick":
        for port, msg in executor.tick(now):
            if port == "setpoint_out":
                node.send_output("setpoint_out", encode(msg))
            elif port == "trajectory_out":
                node.send_output("trajectory_out", encode(msg))
            elif port == "execution_status":
                node.send_output("execution_status", _json_array(msg))


def run(node, executor: TrajectoryExecutor, events: Optional[Iterable[dict]] = None,
        clock: Callable[[], float] = time.monotonic) -> None:
    for event in node if events is None else events:
        if event["type"] == "INPUT":
            try:
                handle_event(node, executor, event, clock())
            except Exception as exc:  # noqa: BLE001 - one bad event must not end the node
                print(f"[Executor] error handling {event.get('id')}: {exc}")
                traceback.print_exc()
        elif event["type"] == "STOP":
            print("[Executor] stopping")
            break


def main():
    print("=== Dora-MoveIt Trajectory Executor (arm controller contract 1.x) ===")
    path = os.environ.get("ROBOT_DESCRIPTION")
    if not path:
        hint = " (only ROBOT_CONFIG_MODULE is set)" if os.environ.get("ROBOT_CONFIG_MODULE") else ""
        raise SystemExit(f"[Executor] from A2 the executor needs an arm description (ROBOT_DESCRIPTION){hint}: "
                         f"joints are addressed by name; see docs/ARM_CONTROLLER_CONTRACT.md")
    from dora_moveit.config import load_config
    from dora_moveit.description.arm import load_arm_description

    load_config()  # same checks as the other core nodes (for example both variables set)
    desc = load_arm_description(Path(path))
    cfg = ExecutorConfig.from_env(os.environ)
    executor = TrajectoryExecutor.from_description(desc, cfg)
    print(f"[Executor] arm {desc.name}: chains {list(executor.spec)}, {executor.n} joints; mode {cfg.mode}"
          + (f" ({cfg.timing})" if cfg.mode == "trajectory" else ""))

    from dora import Node

    node = Node()
    run(node, executor)


if __name__ == "__main__":
    main()
