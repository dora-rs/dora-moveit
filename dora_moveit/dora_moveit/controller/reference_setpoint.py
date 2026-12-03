"""Reference stand-in for an arm adapter in setpoint mode (docs/ARM_CONTROLLER_CONTRACT.md).

An ideal simulated arm (``SimArm``) behind ``SetpointAdapterCore``: it keeps the contract and is what the L1
conformance checks run against. The core's ``hold`` and ``estop`` are carried out as "brake at the acceleration
limit, then hold where the arm came to rest" (the contract's "decelerate and hold the current position"). ``REF_FAULT`` turns it into a stand-in with one fault, so that the checks can be
shown to catch it.

Environment:
    ROBOT_DESCRIPTION   arm description file (required)
    ARM_TRUTH_LOG       ground-truth log file (optional; JSON lines, see ``truth.py``)
    REF_INITIAL_POSE    named pose to start in (default ``home``)
    REF_FAULT           empty for the good stand-in, or one of ``SETPOINT_FAULTS``

Inputs: ``joint_setpoint``, ``stop``, ``estop``, ``release``, ``tick`` (a dora timer, e.g. ``dora/timer/millis/10``).
Outputs: ``arm_joint_state`` (every tick), ``arm_status`` (on change, else every ``STATUS_PERIOD_S``).

Run as ``python -m dora_moveit.controller.reference_setpoint`` or by file path from a dataflow.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, Iterable, Mapping, Optional

import numpy as np
import pyarrow as pa

from dora_moveit.controller.adapter_core import AdapterCommand, SetpointAdapterCore
from dora_moveit.controller.messages import (
    DEFAULTS,
    Ack,
    ArmStatus,
    ChainState,
    ContractError,
    ExecState,
    JointState,
    chain_spec,
    decode_estop,
    decode_request,
    decode_setpoint,
    encode,
)
from dora_moveit.controller.sim_arm import SimArm
from dora_moveit.controller.truth import TruthLog
from dora_moveit.description.arm import load_arm_description

COMMON_FAULTS = (
    "boot_motion",           # 0.5 s after start, goes to the middle of the joint ranges by itself
    "stop_never_confirmed",  # stops, but never reports the stop confirmed
    "confirm_while_moving",  # reports a stop confirmed at once and keeps moving for 0.5 s
    "estop_not_latched",     # the next command (setpoint or trajectory) clears the estop by itself
    "drop_malformed_estop",  # ignores an estop message that is not a well-formed {"reason": str}
    "ignore_limits",         # follows commands outside the joint limits
    "velocity_zero",         # reports velocity 0.0 although the arm moves
)
SETPOINT_FAULTS = COMMON_FAULTS + (
    "ignore_expiry",         # keeps following the last setpoint after it expired
)

BOOT_MOTION_DELAY_S = 0.5
COAST_S = 0.5
STATUS_PERIOD_S = 0.1  # well inside the contract's status_max_interval_s
MAX_STEP_S = 0.05      # a late tick does not make the arm jump
AUTO_RELEASE_ID = "auto_release"


def _well_formed_estop(value) -> bool:
    try:
        d = json.loads(bytes(value.to_pylist()).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return False
    return isinstance(d, dict) and set(d) == {"reason"} and isinstance(d["reason"], str)


class StandIn:
    """What both stand-ins share: the simulated arm, the truth log, the stop/estop/release handling, outputs."""

    mode = "setpoint"
    timing: Optional[str] = None
    faults = SETPOINT_FAULTS

    def __init__(self, env: Mapping[str, str], out: Callable[[str, pa.Array], None], clock: Callable[[], float],
                 wall: Callable[[], float]):
        self.fault = (env.get("REF_FAULT") or "").strip()
        if self.fault and self.fault not in self.faults:
            raise ValueError(f"REF_FAULT={self.fault!r} is not a fault of the {self.mode} stand-in "
                             f"(one of {list(self.faults)})")
        path = env.get("ROBOT_DESCRIPTION")
        if not path:
            raise ValueError("ROBOT_DESCRIPTION is not set: the stand-in needs an arm description file")
        desc = load_arm_description(Path(path))
        self.spec = chain_spec(desc)
        pose = env.get("REF_INITIAL_POSE") or "home"
        self.lower: Dict[str, np.ndarray] = {}
        self.upper: Dict[str, np.ndarray] = {}
        self.arms: Dict[str, SimArm] = {}
        for c in desc.chains:
            if pose not in c.named_poses:
                raise ValueError(f"REF_INITIAL_POSE={pose!r}: chain {c.name} has no such named pose "
                                 f"({sorted(c.named_poses)})")
            self.lower[c.name] = np.array([j.lower for j in c.joints])
            self.upper[c.name] = np.array([j.upper for j in c.joints])
            self.arms[c.name] = SimArm(len(c.joints), np.array([j.velocity for j in c.joints]),
                                       np.array(c.named_poses[pose]))
        if self.fault == "ignore_limits":
            lower = {c: np.full_like(v, -np.inf) for c, v in self.lower.items()}
            upper = {c: np.full_like(v, np.inf) for c, v in self.upper.items()}
        else:
            lower, upper = self.lower, self.upper
        self.core = SetpointAdapterCore(self.spec, lower, upper, DEFAULTS)
        self.truth = TruthLog(Path(env["ARM_TRUTH_LOG"]) if env.get("ARM_TRUTH_LOG") else None)
        # outputs go through a literal send_output("...") so the port registry scan sees the port names
        self.node = SimpleNamespace(send_output=out)
        self.clock, self.wall = clock, wall

        self.t_start = clock()
        self.last_tick: Optional[float] = None
        self.q = {c: a.q.copy() for c, a in self.arms.items()}
        self.ever_tracked = False
        self.last_track: Optional[Dict[str, np.ndarray]] = None
        self.pending_stop: Optional[tuple] = None  # confirm_while_moving: (id, due)
        self.coast_target: Optional[Dict[str, np.ndarray]] = None
        self.forced_stop_id: Optional[str] = None
        self.hold_key: Optional[tuple] = None  # the core's current hold, to notice a new one
        self.rest: Optional[Dict[str, np.ndarray]] = None  # where the arm came to rest in it
        self.last_status: Optional[ArmStatus] = None
        self.last_status_t = -math.inf

    # ------------------------------------------------------------ events

    def handle(self, event: dict) -> bool:
        """One dora event; ``False`` when the node should end."""
        now = self.clock()
        kind = event["type"]
        if kind == "INPUT":
            event_id = event["id"]
            value = event.get("value")
            if event_id == "tick":
                self.on_tick(now)
            elif event_id == "stop":
                try:
                    id = decode_request(value)
                except ContractError:
                    id = "malformed_stop"
                self.stop(id, now)
            elif event_id == "estop":
                if self.fault == "drop_malformed_estop" and not _well_formed_estop(value):
                    return True
                self.estop(decode_estop(value), now)
            elif event_id == "release":
                try:
                    self.core.on_release(decode_request(value), now)
                except ContractError as exc:
                    print(f"[stand-in] release ignored: {exc}")
            else:
                self.on_command(event_id, value, now)
        elif kind == "INPUT_CLOSED":
            self.upstream_lost(event["id"], now)
        elif kind == "NODE_FAILED":
            for port in event.get("affected_input_ids") or []:
                self.upstream_lost(port, now)
        elif kind == "STOP":
            return False
        self.send_status(now)
        return True

    def on_command(self, event_id: str, value, now: float) -> None:
        if event_id == "joint_setpoint":
            try:
                sp = decode_setpoint(value)
            except ContractError as exc:
                self.core.refuse("not_finite" if "finite" in str(exc) else "format", now)
                return
            if self.core.latched and self.fault == "estop_not_latched":
                self.core.on_release(AUTO_RELEASE_ID, now)
            if self.fault == "ignore_expiry":
                sp = dataclasses.replace(sp, expires_in=math.inf)
            self.core.on_setpoint(sp, now)

    def stop(self, id: str, now: float) -> None:
        if self.fault == "confirm_while_moving" and self.pending_stop is None:
            self.forced_stop_id = id
            self.pending_stop = (id, now + COAST_S)
            self.coast_target = self.last_track if self.mode == "setpoint" else None
            return
        self.do_stop(id, now)

    def do_stop(self, id: str, now: float) -> None:
        self.core.on_stop(id, now)

    def estop(self, reason: str, now: float) -> None:
        self.pending_stop, self.coast_target = None, None
        self.core.on_estop(reason, now)

    def upstream_lost(self, port: str, now: float) -> None:
        self.core.on_upstream_lost(port, now)

    # ------------------------------------------------------------ control cycle

    def before_step(self, now: float) -> None:
        """Hook: feed the core before the command is read (trajectory interpolation)."""

    def after_state(self, now: float) -> None:
        """Hook: after the new measurement is known (trajectory arrival)."""

    def on_tick(self, now: float) -> None:
        dt = 0.0 if self.last_tick is None else min(max(now - self.last_tick, 0.0), MAX_STEP_S)
        self.last_tick = now
        if self.pending_stop is not None and now >= self.pending_stop[1]:
            id, _ = self.pending_stop
            self.pending_stop, self.coast_target = None, None
            self.do_stop(id, now)
        self.before_step(now)
        targets = self.arm_targets(self.core.command(now), now)

        v_true = {}
        for c, arm in self.arms.items():
            self.q[c], v_true[c] = arm.step(None if targets is None else targets[c], dt)
        self.truth.write(self.wall(), self.q)
        chains = {}
        for c, names in self.spec.items():
            v = np.zeros_like(v_true[c]) if self.fault == "velocity_zero" else v_true[c]
            chains[c] = ChainState(names, tuple(float(x) for x in self.q[c]), tuple(float(x) for x in v))
        self.node.send_output("arm_joint_state", encode(JointState(self.wall(), chains)))
        self.core.on_state(self.q, v_true, now)  # the stand-in judges "still" by the true velocity
        self.after_state(now)

    def arm_targets(self, cmd: AdapterCommand, now: float) -> Optional[Dict[str, np.ndarray]]:
        if cmd.kind == "track":
            self.ever_tracked = True
            self.last_track = cmd.target
        if self.pending_stop is not None and self.coast_target is not None:
            return self.coast_target
        if (self.fault == "boot_motion" and not self.ever_tracked and cmd.kind == "hold"
                and now - self.t_start >= BOOT_MOTION_DELAY_S):
            return {c: (self.lower[c] + self.upper[c]) / 2 for c in self.spec}
        if cmd.kind == "track" or cmd.target is None:
            self.hold_key, self.rest = None, None
            return cmd.target
        # hold and estop: brake to a standstill, then stay where the arm came to rest. Steering back to the
        # position measured when the hold began would overshoot and return, and the arm would move after its
        # stop was confirmed (all joints brake in the same time tau, so they pass zero speed together).
        key = (cmd.kind,) + tuple(float(x) for c in sorted(cmd.target) for x in cmd.target[c])
        if key != self.hold_key:
            self.hold_key, self.rest = key, None
        if self.rest is None:
            if any(np.any(a.v) for a in self.arms.values()):
                return None
            self.rest = {c: a.q.copy() for c, a in self.arms.items()}
        return self.rest

    # ------------------------------------------------------------ status

    def execution(self) -> Optional[ExecState]:
        return None

    def current_status(self, now: float) -> ArmStatus:
        s = self.core.status(now, mode=self.mode, enabled=True)
        s = dataclasses.replace(s, timing=self.timing, execution=self.execution())
        if self.pending_stop is not None or (s.stop is not None and s.stop.id == self.forced_stop_id):
            s = dataclasses.replace(s, stop=Ack(self.forced_stop_id, "confirmed"))
        if self.fault == "stop_never_confirmed" and s.stop is not None and s.stop.state == "confirmed":
            s = dataclasses.replace(s, stop=Ack(s.stop.id, "issued"))
        return s

    def send_status(self, now: float) -> None:
        s = self.current_status(now)
        changed = self.last_status is None or dataclasses.replace(s, stamp=0.0) != self.last_status
        if changed or now - self.last_status_t >= STATUS_PERIOD_S - 1e-9:
            self.node.send_output("arm_status", encode(dataclasses.replace(s, stamp=self.wall())))
            self.last_status, self.last_status_t = dataclasses.replace(s, stamp=0.0), now

    def close(self) -> None:
        self.truth.close()


def run_stand_in(cls, events: Iterable[dict], out, env, clock, wall) -> None:
    stand_in = cls(env, out, clock, wall)
    try:
        for event in events:
            if not stand_in.handle(event):
                break
    finally:
        stand_in.close()


def run(events: Iterable[dict], out: Callable[[str, pa.Array], None], env: Mapping[str, str] = os.environ,
        clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time) -> None:
    """The node's main loop: dora events in, ``out(port, array)`` for every output."""
    run_stand_in(StandIn, events, out, env, clock, wall)


def main() -> None:
    from dora import Node

    node = Node()
    run(node, node.send_output)


if __name__ == "__main__":
    main()
