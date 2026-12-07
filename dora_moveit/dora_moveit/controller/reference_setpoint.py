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
    REF_END_EFFECTOR    ``gripper`` for a fake gripper (first order, time constant ``GRIPPER_TAU_S``, starts at
                        ``GRIPPER_INITIAL``), or empty for none: the ``end_effector`` input is then ignored and
                        ``arm_status`` has no ``end_effector``
    REF_GRIPPER_OBJECT  empty, or a position in (0, 1): a closing gripper stops there

Inputs: ``joint_setpoint``, ``stop``, ``estop``, ``release``, ``end_effector`` (a gripper command, with
``REF_END_EFFECTOR=gripper``), ``tick`` (a dora timer, e.g. ``dora/timer/millis/10``).
Outputs: ``arm_joint_state`` (every tick), ``arm_status`` (on change, else every ``STATUS_PERIOD_S``; with a gripper
it carries ``end_effector``, whose measured position alone is no change). The truth log rows carry the gripper
position under ``end_effector``. A lost upstream (``joint_setpoint``, ``joint_trajectory``, ``estop``) is a stop for
the gripper too.

Every output is stamped (contract 1.2, ``SourceStamper``): ``arm_joint_state`` with the time of the step that
produced the positions, ``arm_status`` with the newest such read time, only when it is sent. Faults of the stamps
(``stamp_*`` below): a skipped seq, a stamp that goes backwards, a wall-clock stamp, a stop without its stamp, a stop
stamped with the read time.

Faults of the gripper (any ``REF_FAULT`` list below also applies): ``gripper_opens_on_estop`` (on estop the gripper
goes to 1.0), ``gripper_accepts_out_of_range`` (a position above 1 is taken as 1.0 instead of refused),
``gripper_ignores_estop`` (a faster gripper, time constant ``GRIPPER_FAST_TAU_S``, that keeps going to its target on
estop and does not end the command).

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

from dora_moveit.controller.adapter_core import UPSTREAM_PORTS, AdapterCommand, SetpointAdapterCore
from dora_moveit.controller.end_effector_core import GripperCore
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
from dora_moveit.controller.source_stamps import SourceStamper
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
    "gripper_opens_on_estop",       # on estop the fake gripper goes to 1.0
    "gripper_accepts_out_of_range",  # a gripper position above 1 is taken as 1.0 instead of refused
    "gripper_ignores_estop",        # the fake gripper (time constant 0.1 s) keeps closing on estop
    "stamp_seq_skip",        # skips one arm_joint_state seq (a lost message, never renumbered)
    "stamp_backwards",       # one arm_joint_state stamp is 1 ms below the previous one
    "stamp_wall_clock",      # stamps with time.time_ns() instead of the monotonic clock
    "stamp_unstamped_stop",  # a stamped arm_status whose stop lacks stop.stamp_mono_ns (sent as raw JSON)
    "stamp_stop_at_read",    # stamps the stop with the status's read time (before the stop arrived), not its report
)
SETPOINT_FAULTS = COMMON_FAULTS + (
    "ignore_expiry",         # keeps following the last setpoint after it expired
)

BOOT_MOTION_DELAY_S = 0.5
COAST_S = 0.5
STATUS_PERIOD_S = 0.1  # well inside the contract's status_max_interval_s
MAX_STEP_S = 0.05      # a late tick does not make the arm jump
GRIPPER_INITIAL = 0.5
GRIPPER_TAU_S = 0.2
GRIPPER_FAST_TAU_S = 0.1  # fault gripper_ignores_estop: done closing before the hold is judged
AUTO_RELEASE_ID = "auto_release"
STAMP_FAULT_TICK = 20  # the stamp faults act on the 20th arm_joint_state


def _well_formed_estop(value) -> bool:
    try:
        d = json.loads(bytes(value.to_pylist()).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return False
    return isinstance(d, dict) and set(d) == {"reason"} and isinstance(d["reason"], str)


def _clamp_gripper_position(value):
    """Fault ``gripper_accepts_out_of_range``: a JSON command with a position above 1 gets 1.0."""
    try:
        d = json.loads(bytes(value.to_pylist()).decode("utf-8"))
        if isinstance(d, dict) and isinstance(d.get("position"), (int, float)) and d["position"] > 1:
            d["position"] = 1.0
            return pa.array(list(json.dumps(d).encode("utf-8")), type=pa.uint8())
    except Exception:  # noqa: BLE001
        pass
    return value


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
        kind = (env.get("REF_END_EFFECTOR") or "").strip()
        if kind not in ("", "gripper"):
            raise ValueError(f"REF_END_EFFECTOR={kind!r}: empty or 'gripper'")
        self.gripper: Optional[GripperCore] = GripperCore(GRIPPER_INITIAL) if kind == "gripper" else None
        self.gripper_pos = GRIPPER_INITIAL
        obj = (env.get("REF_GRIPPER_OBJECT") or "").strip()
        self.gripper_object: Optional[float] = float(obj) if obj else None
        if self.gripper_object is not None and not 0.0 < self.gripper_object < 1.0:
            raise ValueError(f"REF_GRIPPER_OBJECT={obj!r}: empty or a number in (0, 1)")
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
        # CLOCK_MONOTONIC ns; with a fake clock (tests) the clock itself
        self.mono_ns: Callable[[], int] = (time.monotonic_ns if clock is time.monotonic
                                           else lambda: int(round(clock() * 1e9)))
        self.stamper = SourceStamper(mono_ns=self.mono_ns)
        self.read_ns = self.mono_ns()  # when the newest measurement was read (the initial pose, until a tick)
        self.n_states = 0
        self.prev_state_read_ns = 0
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
            elif event_id == "end_effector":
                if self.gripper is not None:
                    self.on_gripper_command(value, now)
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

    def on_gripper_command(self, value, now: float) -> None:
        if self.fault == "gripper_accepts_out_of_range":
            value = _clamp_gripper_position(value)
        self.gripper.on_command(value, now, latched=self.core.latched)

    def stop(self, id: str, now: float) -> None:
        if self.gripper is not None:
            self.gripper.on_stop(now)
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
        if self.gripper is not None and self.fault != "gripper_ignores_estop":
            self.gripper.on_estop(now)
        self.core.on_estop(reason, now)

    def upstream_lost(self, port: str, now: float) -> None:
        if self.gripper is not None and port in UPSTREAM_PORTS:  # treated as a stop: the gripper holds too
            self.gripper.on_stop(now)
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
        self.read_ns = time.time_ns() if self.fault == "stamp_wall_clock" else self.mono_ns()
        self.step_gripper(dt, now)
        self.truth.write(self.wall(), self.q, self.gripper_pos if self.gripper is not None else None)
        chains = {}
        for c, names in self.spec.items():
            v = np.zeros_like(v_true[c]) if self.fault == "velocity_zero" else v_true[c]
            chains[c] = ChainState(names, tuple(float(x) for x in self.q[c]), tuple(float(x) for x in v))
        self.send_state(JointState(self.wall(), chains))
        self.core.on_state(self.q, v_true, now)  # the stand-in judges "still" by the true velocity
        self.after_state(now)

    def send_state(self, state: JointState) -> None:
        """Stamp (only here, as it is sent) and send ``arm_joint_state``."""
        self.n_states += 1
        if self.fault == "stamp_seq_skip" and self.n_states == STAMP_FAULT_TICK:
            self.stamper.stamp_state(state, self.read_ns)  # takes a seq that is never sent
        stamped = self.stamper.stamp_state(state, self.read_ns)
        if self.fault == "stamp_backwards" and self.n_states == STAMP_FAULT_TICK:
            # the stamper refuses a lower stamp: edit the stamped message (seq stays +1)
            stamped = dataclasses.replace(stamped, source=dataclasses.replace(
                stamped.source, stamp_mono_ns=max(self.prev_state_read_ns - 1_000_000, 0)))
        self.prev_state_read_ns = self.read_ns
        self.node.send_output("arm_joint_state", encode(stamped))

    def step_gripper(self, dt: float, now: float) -> None:
        if self.gripper is None:
            return
        cmd = self.gripper.command()
        if self.fault == "gripper_opens_on_estop" and self.core.latched:
            cmd = 1.0
        tau = GRIPPER_FAST_TAU_S if self.fault == "gripper_ignores_estop" else GRIPPER_TAU_S
        pos = self.gripper_pos + (cmd - self.gripper_pos) * (1.0 - math.exp(-dt / tau))
        obj = self.gripper_object
        if obj is not None and self.gripper_pos >= obj and pos < obj:
            pos = obj  # a closing gripper cannot go below the object
        self.gripper_pos = pos
        self.gripper.on_measure(pos, now)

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
        if self.gripper is not None:
            s = dataclasses.replace(s, end_effector=self.gripper.status())
        return s

    def send_status(self, now: float) -> None:
        s = self.current_status(now)
        key = dataclasses.replace(s, stamp=0.0)
        if key.end_effector is not None:  # the measured opening alone is no change: it goes out every period
            key = dataclasses.replace(key, end_effector=dataclasses.replace(key.end_effector, position=0.0))
        changed = self.last_status is None or key != self.last_status
        if changed or now - self.last_status_t >= STATUS_PERIOD_S - 1e-9:
            stamped = self.stamper.stamp_status(dataclasses.replace(s, stamp=self.wall()), self.read_ns)
            if self.fault == "stamp_stop_at_read" and stamped.stop is not None:
                stamped = dataclasses.replace(stamped, stop=dataclasses.replace(stamped.stop, stamp_mono_ns=self.read_ns))
            if self.fault == "stamp_unstamped_stop" and stamped.stop is not None:
                body = json.loads(bytes(encode(stamped).to_pylist()))
                del body["stop"]["stamp_mono_ns"]  # the codec refuses this status: raw JSON
                self.node.send_output("arm_status", pa.array(list(json.dumps(body, separators=(",", ":")).encode(
                    "utf-8")), type=pa.uint8()))
            else:
                self.node.send_output("arm_status", encode(stamped))
            self.last_status, self.last_status_t = key, now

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
