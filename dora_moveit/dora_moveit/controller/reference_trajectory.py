"""Reference stand-in for an arm adapter in trajectory mode (docs/ARM_CONTROLLER_CONTRACT.md).

It takes a whole ``joint_trajectory`` and follows it itself, ``timing: exact``: the target is the trajectory
linearly interpolated at the points' ``t``. It reports ``succeeded`` only when its own measured position is within
the message's ``goal_tolerance`` of the last point, and ``failed`` (``not_arrived``) when that has not happened
``goal_time_tolerance`` after the last point. The interpolated targets go through ``SetpointAdapterCore``, so
stop, estop, release and the stillness test are the same as in the setpoint stand-in. A trajectory that arrives
while a stop is ``issued`` is dropped and not started, as a setpoint is.

Environment and outputs as ``reference_setpoint``; ``REF_FAULT`` is empty or one of ``TRAJECTORY_FAULTS``.
Inputs: ``joint_trajectory``, ``stop``, ``estop``, ``release``, ``tick``.

Run as ``python -m dora_moveit.controller.reference_trajectory`` or by file path from a dataflow.
"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, Iterable, Mapping, Optional

import numpy as np
import pyarrow as pa

from dora_moveit.controller.messages import (
    DEFAULTS,
    ChainTarget,
    ContractError,
    ExecState,
    Setpoint,
    decode_trajectory,
    order_by_description,
)
from dora_moveit.controller.reference_setpoint import AUTO_RELEASE_ID, COMMON_FAULTS, StandIn, run_stand_in

TRAJECTORY_FAULTS = COMMON_FAULTS + (
    "success_before_arrival",  # reports succeeded when the interpolation ends; the arm runs at half speed
)
ACTIVE = ("accepted", "running")


class TrajectoryStandIn(StandIn):
    mode = "trajectory"
    timing = "exact"
    faults = TRAJECTORY_FAULTS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.exec: Optional[ExecState] = None
        self.traj: Optional[dict] = None     # the running trajectory
        self.final: Optional[Dict[str, np.ndarray]] = None  # held after success
        self.seq = 0

    def execution(self) -> Optional[ExecState]:
        return self.exec

    # ------------------------------------------------------------ commands

    def on_command(self, event_id: str, value, now: float) -> None:
        if event_id != "joint_trajectory":
            return
        if self.core.stop_pending(now):
            # dropped, not started: inputs can arrive out of order, so it may have been sent before the stop, and
            # the player would resume it once the stop ends
            return
        try:
            traj = decode_trajectory(value)
        except ContractError as exc:
            print(f"[stand-in] trajectory refused: {exc}")
            self.core.on_fault("trajectory_refused:format", False, now)
            return
        if self.core.latched:
            if self.fault != "estop_not_latched":
                return  # dropped while latched
            self.core.on_release(AUTO_RELEASE_ID, now)
        try:
            points = [order_by_description({c: ChainTarget(traj.chains[c], p.chains[c]) for c in traj.chains},
                                           self.spec) for p in traj.points]
        except ContractError:
            self._refuse(traj.id, "names", now)
            return
        if not points:
            self._refuse(traj.id, "empty", now)
            return
        lower, upper = self.core.lower, self.core.upper
        if any(np.any(p[c] < lower[c]) or np.any(p[c] > upper[c]) for p in points for c in p):
            self._refuse(traj.id, "limits", now)
            return
        self._replace(now)
        times = [p.t for p in traj.points]
        if times[0] > 0:  # start from where the arm is
            times.insert(0, 0.0)
            points.insert(0, {c: q.copy() for c, q in self.q.items()})
        self.traj = {"id": traj.id, "t0": now, "times": np.array(times), "points": points, "t_end": times[-1],
                     "tol": traj.goal_tolerance, "time_tol": traj.goal_time_tolerance, "reported": False}
        self.final = None
        self.exec = ExecState(traj.id, "accepted", "")

    def _interp(self, t: float) -> Dict[str, np.ndarray]:
        tr = self.traj
        out = {}
        for c in self.spec:
            qs = np.array([p[c] for p in tr["points"]])
            out[c] = np.array([np.interp(t, tr["times"], qs[:, j]) for j in range(qs.shape[1])])
        return out

    def _feed(self, target: Dict[str, np.ndarray], now: float) -> None:
        self.seq += 1
        chains = {c: ChainTarget(self.spec[c], tuple(float(x) for x in target[c])) for c in self.spec}
        self.core.on_setpoint(Setpoint(self.seq, DEFAULTS.setpoint_expiry_s, chains), now)

    def _end(self, state: str, reason: str) -> None:
        if self.exec is not None and self.exec.state in ACTIVE:
            self.exec = ExecState(self.exec.id, state, reason)
        self.traj, self.final = None, None

    def _replace(self, now: float) -> None:
        """A new trajectory arrived: a running one is cancelled, and that is reported before the new one."""
        if self.traj is not None:
            self._end("cancelled", "replaced")
            self.send_status(now)

    def _refuse(self, id: str, reason: str, now: float) -> None:
        """A refused trajectory also ends a running one; the arm holds where it is (as for a refused setpoint)."""
        if self.traj is not None:
            self._replace(now)
            self.core.hold(now)
        self.exec = ExecState(id, "failed", "refused:" + reason)

    def do_stop(self, id: str, now: float) -> None:
        if self.core.is_repeated_stop(id):
            return  # a re-sent stop: nothing new
        self._end("stopped", "stop")
        super().do_stop(id, now)

    def estop(self, reason: str, now: float) -> None:
        self._end("stopped", "estop")
        super().estop(reason, now)

    def upstream_lost(self, port: str, now: float) -> None:
        if port in ("joint_trajectory", "estop"):
            self._end("stopped", "upstream_lost")
        super().upstream_lost(port, now)

    # ------------------------------------------------------------ control cycle

    def before_step(self, now: float) -> None:
        if self.traj is not None:
            t = now - self.traj["t0"]
            if self.exec.state == "accepted":
                self.exec = ExecState(self.exec.id, "running", "")
            slow = self.fault == "success_before_arrival"
            self._feed(self._interp(t / 2 if slow else t), now)
        elif self.final is not None:
            self._feed(self.final, now)

    def after_state(self, now: float) -> None:
        tr = self.traj
        if tr is None:
            return
        t = now - tr["t0"]
        last = tr["points"][-1]
        if self.fault == "success_before_arrival":
            if t >= tr["t_end"] and not tr["reported"]:
                tr["reported"] = True
                self.exec = ExecState(tr["id"], "succeeded", "")
            if t / 2 >= tr["t_end"]:
                self.traj, self.final = None, last
            return
        if t < tr["t_end"]:
            return
        error = max(float(np.max(np.abs(self.q[c] - last[c]))) for c in self.spec)
        if error <= tr["tol"]:
            self.exec = ExecState(tr["id"], "succeeded", "")
            self.traj, self.final = None, last
        elif t > tr["t_end"] + tr["time_tol"]:
            self.exec = ExecState(tr["id"], "failed", "not_arrived")
            self.traj = None  # no more targets: the setpoint expires and the arm holds where it is


def run(events: Iterable[dict], out: Callable[[str, pa.Array], None], env: Mapping[str, str] = os.environ,
        clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time) -> None:
    """The node's main loop: dora events in, ``out(port, array)`` for every output."""
    run_stand_in(TrajectoryStandIn, events, out, env, clock, wall)


def main() -> None:
    from dora import Node

    node = Node()
    run(node, node.send_output)


if __name__ == "__main__":
    main()
