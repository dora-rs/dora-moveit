#!/usr/bin/env python3
"""Arm safety gate: the only path from the executor to the arm adapter (docs/ARM_CONTROLLER_CONTRACT.md).

Inputs: ``setpoint_in``, ``trajectory_in`` (from the executor), ``stop_request``, ``estop_request``,
``release_request``, ``end_effector_in`` (a gripper command from an app), ``arm_status`` (from the adapter),
``tick``.
Outputs: ``joint_setpoint``, ``joint_trajectory``, ``stop``, ``estop``, ``release``, ``end_effector`` (to the adapter), ``halt``
(to the executor, ``{"reason": str}``, optionally with ``cancel_through``), ``gate_status``.

Rules:
- An estop latches the gate (local mode: an ``estop_request`` or an adapter status with ``estop``; external mode:
  the adapter status, and also an ``estop_request``, which is forwarded and latches at once). While latched,
  setpoints and trajectories are dropped and counted.
- ``stop_request`` is forwarded with its id unchanged and also halts the executor; it does not latch.
- A ``stop_request`` or ``estop_request`` may carry ``cancel_through`` (the app's newest plan request id); its
  ``halt`` carries it on, so the executor never runs a plan of that app that was still in the planner. The adapter
  gets ``stop {"id"}`` and ``estop {"reason"}`` only. A malformed ``stop_request`` is still a stop (id
  ``malformed_stop``) and a malformed ``estop_request`` still an estop (``malformed_estop``), both without it.
- Local mode: ``release_request`` is forwarded while latched; the gate unlatches when the adapter reports no
  ``estop`` and ``release`` done for that id. External mode: a release is not forwarded; the gate unlatches when
  the adapter's ``estop`` clears (the whole machine released it).
- After a forwarded ``stop`` the gate holds back (drops, ``last_drop = "stop_pending"``) every setpoint and
  trajectory until the adapter reports that stop id ``confirmed`` or ``failed``. The hold ends at the latest
  ``stop_confirm_timeout_s`` + 0.5 s after forwarding; the adapter's first report of the id (``issued`` included)
  moves that deadline, only later, to ``stop_confirm_timeout_s`` + 0.5 s after the report. The adapter's own timer
  starts when it receives the stop, no later than that report, so the gate sends no new motion while the adapter
  holds the stop ``issued``. If the adapter never reports the id, the hold ends at the first deadline
  (``last_drop = "stop_unanswered"``). A setpoint or trajectory already on its way when the stop went out is
  dropped by the adapter if it arrives while the stop is ``issued`` (contract). Known limit: one that arrives only
  after the adapter answered the stop (for example a stop confirmed at once because the arm was still) is
  followed; closing that needs a marker on ``stop``, which a later contract version may add.
- A setpoint or trajectory dropped because a stop is pending or an estop is latched also sends ``halt`` to the
  executor (``{"reason": "stop_pending"}`` or ``{"reason": "estop_latched"}``), so the executor ends that
  execution as ``stopped``. Without it an execution that started during the hold would keep
  advancing its path time and resume mid-path, with a position step, once the hold ends. Every dropped motion
  message is halted, with no rate limit: setpoints carry no execution id (their ``seq`` runs on across
  executions), so the gate cannot tell a second execution from the in-flight copy of the first, and a limit would
  leave the second one running. The cost is at most a halt per dropped message (a halt reaching an idle executor
  is ignored, and the executor stops sending once it ends the execution).
- A forwarded ``estop`` is sent again every ``RESEND_S`` until the adapter reports ``estop``; a forwarded ``stop``
  (same id) until the adapter's ``arm_status.stop`` carries that id (in any state) or the stop hold ends. A lost
  message is then repaired; a copy can still arrive before the adapter's first report, so adapters should treat a
  repeated estop or a repeated stop with the same id as one. The stop-pending hold itself still lasts until the
  id is ``confirmed`` or ``failed`` (or its deadline).
- A gripper command (``end_effector_in``) is decoded with the contract decoder and forwarded as ``end_effector``.
  While an estop is latched or a stop is pending it is dropped (``estop_latched`` / ``stop_pending``), and a
  malformed one is dropped (``malformed:<reason>``). Every drop is counted, sets ``last_drop`` to
  ``end_effector:<reason>`` and is reported at once in ``gate_status.end_effector_dropped``
  (``{"id": str | null, "reason": str}``, present only after a drop). A gripper command never sends ``halt`` and
  never changes the latch, the pending stop or the release logic. ``gate_status.adapter.end_effector`` relays the
  adapter's gripper state when it reports one; a change of its measured ``position`` alone is not sent at once, it
  goes out with the next heartbeat.
- Nothing from before the latch is replayed after a release.
- Setpoints and trajectories must match the arm description (chains, joints), be finite and lie within the limits
  (no tolerance: the executor has clamped already); others are dropped, with the reason in ``last_drop``.

Every method takes ``now`` (monotonic seconds) and returns ``[(port, message)]``: Setpoint/Trajectory objects
for the two forwarded ports, plain dicts (JSON) for the others.
"""

from __future__ import annotations

import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pyarrow as pa

from dora_moveit.controller.messages import (
    DEFAULTS,
    ArmStatus,
    ChainTarget,
    ContractError,
    EndEffectorRefused,
    Setpoint,
    Trajectory,
    chain_spec,
    decode_end_effector,
    decode_request,
    decode_setpoint,
    decode_status,
    decode_trajectory,
    encode,
    end_effector_id,
    order_by_description,
    valid_expires_in,
)
from dora_moveit.safety.request_messages import decode_estop_request, decode_stop_request

Outputs = List[Tuple[str, object]]
MODE_CHOICES = ("local", "external")
STOP_ANSWER_MARGIN_S = 0.5
MALFORMED_STOP = "malformed_stop"
RESEND_S = 0.2       # interval of re-sending an estop or stop the adapter has not acknowledged
_EPS = 1e-9


def _halt(reason: str, cancel_through: Optional[int]) -> dict:
    return {"reason": reason} if cancel_through is None else {"reason": reason, "cancel_through": cancel_through}


class ArmGate:
    def __init__(self, mode: str, spec: Dict[str, Tuple[str, ...]], lower: Dict[str, np.ndarray],
                 upper: Dict[str, np.ndarray], wall: Callable[[], float] = time.time):
        if mode not in MODE_CHOICES:
            raise ValueError(f"mode must be one of {MODE_CHOICES}, got {mode!r}")
        self.mode = mode
        self.spec = {c: tuple(n) for c, n in spec.items()}
        self.lower = {c: np.asarray(lower[c], dtype=float) for c in self.spec}
        self.upper = {c: np.asarray(upper[c], dtype=float) for c in self.spec}
        self._wall = wall
        self.latched = False
        self.latch_reason: Optional[str] = None
        self.dropped = 0
        self.last_drop: Optional[str] = None
        self.adapter: Optional[ArmStatus] = None
        self._release_id: Optional[str] = None  # local mode: forwarded, waiting for the adapter
        self._adapter_estop_seen = False  # external mode: the adapter has reported the latched estop
        self._stop_id: Optional[str] = None  # a forwarded stop the adapter has not answered yet
        self._stop_deadline = 0.0
        self._stop_reported = False  # the adapter has reported self._stop_id (in any state)
        self._stop_sent_at = 0.0
        self._estop_sent_at = 0.0
        self.end_effector_dropped: Optional[dict] = None
        self._sent_sig: Optional[tuple] = None
        self._sent_at: Optional[float] = None

    # ------------------------------------------------------------ status

    def _adapter_json(self) -> Optional[dict]:
        a = self.adapter
        if a is None:
            return None
        out = {"stamp": a.stamp, "contract": a.contract, "mode": a.mode, "timing": a.timing, "enabled": a.enabled,
                "estop": None if a.estop is None else {"reason": a.estop.reason, "state": a.estop.state},
                "stop": None if a.stop is None else {"id": a.stop.id, "state": a.stop.state},
                "release": None if a.release is None else {"id": a.release.id, "state": a.release.state},
                "execution": None if a.execution is None else
                {"id": a.execution.id, "state": a.execution.state, "reason": a.execution.reason},
                "fault": a.fault}
        e = a.end_effector
        if e is not None:
            out["end_effector"] = {"kind": e.kind, "position": e.position, "target": e.target, "id": e.id,
                                   "state": e.state, "fault": e.fault}
        return out

    def _status(self) -> dict:
        out = {"stamp": self._wall(), "mode": self.mode, "latched": self.latched,
               "latch_reason": self.latch_reason, "dropped": self.dropped, "last_drop": self.last_drop,
               "adapter": self._adapter_json()}
        if self.end_effector_dropped is not None:
            out["end_effector_dropped"] = self.end_effector_dropped
        return out

    def _signature(self) -> tuple:
        # what counts as a change: not the drop counter (it would fire at the setpoint rate), not stamps, and not the
        # gripper's measured position (it would fire at the adapter's status rate while the gripper moves)
        adapter = self._adapter_json()
        if adapter is not None:
            adapter = {k: v for k, v in adapter.items() if k != "stamp"}
            if "end_effector" in adapter:
                adapter["end_effector"] = {k: v for k, v in adapter["end_effector"].items() if k != "position"}
        return (self.latched, self.latch_reason, self.last_drop, json.dumps(adapter, sort_keys=True),
                json.dumps(self.end_effector_dropped, sort_keys=True))

    def _finish(self, out: Outputs, now: float, heartbeat: bool = False) -> Outputs:
        sig = self._signature()
        due = heartbeat and (self._sent_at is None or now - self._sent_at >= DEFAULTS.status_max_interval_s - 1e-9)
        if sig != self._sent_sig or due:
            out.append(("gate_status", self._status()))
            self._sent_sig, self._sent_at = sig, now
        return out

    # ------------------------------------------------------------ latch

    def _latch(self, reason: str) -> None:
        self.latched = True
        self.latch_reason = reason
        self._release_id = None

    def _forward_stop(self, id: str, now: float) -> None:
        self._stop_id = id
        self._stop_deadline = now + DEFAULTS.stop_confirm_timeout_s + STOP_ANSWER_MARGIN_S
        self._stop_reported = False
        self._stop_sent_at = now

    def _note_stop_report(self, st: ArmStatus, now: float) -> None:
        """The adapter's first report of the pending stop id moves the hold's deadline to that report +
        ``stop_confirm_timeout_s`` + the margin (only later). The adapter's own timer starts when it receives the
        stop, which is no later than its first report, so the hold outlasts the adapter's ``issued``."""
        if self._stop_id is None or st.stop is None or st.stop.id != self._stop_id:
            return
        if st.stop.state in ("confirmed", "failed"):
            self._stop_id = None
        elif not self._stop_reported:
            self._stop_reported = True
            if now < self._stop_deadline:  # a hold that already ended (stop_unanswered) is not taken up again
                self._stop_deadline = max(self._stop_deadline,
                                          now + DEFAULTS.stop_confirm_timeout_s + STOP_ANSWER_MARGIN_S)

    def _stop_hold(self, now: float) -> bool:
        if self._stop_id is not None and now >= self._stop_deadline:
            self._stop_id = None
            self.last_drop = "stop_unanswered"
        return self._stop_id is not None

    def _drop(self, reason: str) -> None:
        self.dropped += 1
        self.last_drop = reason

    def _drop_and_halt(self, reason: str, now: float) -> Outputs:
        """Drop held-back motion and end the execution that sent it (a halt for every dropped message)."""
        self._drop(reason)
        return [("halt", {"reason": reason})]

    def _resend(self, now: float) -> Outputs:
        """Re-send an estop the adapter does not report yet, or a stop whose id it does not report yet."""
        out: Outputs = []
        if self.latched and not self._adapter_estop_seen and now - self._estop_sent_at >= RESEND_S - _EPS:
            self._estop_sent_at = now
            out.append(("estop", {"reason": self.latch_reason}))
        reported = self.adapter is not None and self.adapter.stop is not None \
            and self.adapter.stop.id == self._stop_id
        if self._stop_hold(now) and not reported and now - self._stop_sent_at >= RESEND_S - _EPS:
            self._stop_sent_at = now
            out.append(("stop", {"id": self._stop_id}))
        return out

    # ------------------------------------------------------------ requests

    def on_estop_request(self, reason: str, now: float, cancel_through: Optional[int] = None) -> Outputs:
        self._latch(reason)
        self._adapter_estop_seen = False
        self._estop_sent_at = now
        return self._finish([("estop", {"reason": reason}), ("halt", _halt(f"estop:{reason}", cancel_through))],
                            now)

    def on_stop_request(self, id: str, now: float, cancel_through: Optional[int] = None) -> Outputs:
        self._forward_stop(id, now)
        return self._finish([("stop", {"id": id}), ("halt", _halt(f"stop:{id}", cancel_through))], now)

    def on_release_request(self, id: str, now: float) -> Outputs:
        out: Outputs = []
        if self.mode == "external":
            self.last_drop = "release_is_external"
        elif self.latched:
            self._release_id = id
            out.append(("release", {"id": id}))
        else:
            self.last_drop = "release_not_latched"
        return self._finish(out, now)

    def on_input_closed(self, port: str, now: float) -> Outputs:
        if port in ("setpoint_in", "trajectory_in"):
            self._forward_stop(f"upstream_lost:{port}", now)
            return self._finish([("stop", {"id": f"upstream_lost:{port}"})], now)
        return []

    # ------------------------------------------------------------ adapter

    def on_arm_status(self, st: ArmStatus, now: float) -> Outputs:
        self.adapter = st
        out: Outputs = []
        self._note_stop_report(st, now)
        if st.estop is not None:
            if not self.latched:
                self._latch(st.estop.reason)
                self._adapter_estop_seen = True
                out.append(("halt", {"reason": f"estop:{st.estop.reason}"}))
            else:
                self._adapter_estop_seen = True
        elif self.latched:
            if self.mode == "external":
                if self._adapter_estop_seen:
                    self._unlatch()
            elif self._release_id is not None and st.release is not None and st.release.id == self._release_id:
                if st.release.state == "done":
                    self._unlatch()
                elif st.release.state == "refused":
                    self._release_id = None
                    self.last_drop = "release_refused"
        return self._finish(out, now)

    def _unlatch(self) -> None:
        self.latched = False
        self.latch_reason = None
        self._release_id = None
        self._adapter_estop_seen = False

    # ------------------------------------------------------------ motion

    def _check(self, chains: Dict[str, ChainTarget]) -> Optional[str]:
        try:
            ordered = order_by_description(chains, self.spec)
        except ContractError as exc:
            return f"mismatch: {exc}"
        for cname, q in ordered.items():
            if not np.all(np.isfinite(q)):
                return f"not_finite: chain {cname!r}"
            bad = np.nonzero((q < self.lower[cname]) | (q > self.upper[cname]))[0]
            if bad.size:
                j = self.spec[cname][int(bad[0])]
                return f"out_of_limits: chain {cname!r} joint {j!r} = {float(q[bad[0]]):.4f}"
        return None

    def on_setpoint(self, sp: Setpoint, now: float) -> Outputs:
        if self.latched:
            return self._drop_and_halt("estop_latched", now)
        if self._stop_hold(now):
            return self._drop_and_halt("stop_pending", now)
        reason = None if valid_expires_in(sp.expires_in) else f"bad_expires_in: {sp.expires_in!r}"
        reason = reason or self._check(sp.chains)
        if reason:
            self._drop(reason)
            return []  # the reason goes out with the next tick's gate_status (a stream of bad setpoints must not flood)
        return [("joint_setpoint", sp)]

    def on_trajectory(self, tr: Trajectory, now: float) -> Outputs:
        if self.latched:
            return self._drop_and_halt("estop_latched", now)
        if self._stop_hold(now):
            return self._drop_and_halt("stop_pending", now)
        reason = self._trajectory_problem(tr)
        if reason:
            self._drop(reason)
            return []
        return [("joint_trajectory", tr)]

    def _trajectory_problem(self, tr: Trajectory) -> Optional[str]:
        for i, pt in enumerate(tr.points):
            try:
                chains = {c: ChainTarget(tuple(tr.chains[c]), tuple(pt.chains[c])) for c in tr.chains}
            except KeyError as exc:
                return f"mismatch: point {i} has no chain {exc}"
            if len(tr.chains) == 0 or any(len(chains[c].names) != len(chains[c].position) for c in chains):
                return f"mismatch: point {i} does not fit the trajectory's joints"
            reason = self._check(chains)
            if reason:
                return f"{reason} (point {i})"
        if set(tr.chains) != set(self.spec):
            return self._check({c: ChainTarget(tuple(n), tuple(0.0 for _ in n)) for c, n in tr.chains.items()}) \
                or "mismatch: chains differ"
        return None

    def on_end_effector(self, value, now: float) -> Outputs:
        out: Outputs = []
        reason = None
        if self.latched:
            reason = "estop_latched"
        elif self._stop_hold(now):
            reason = "stop_pending"
        else:
            try:
                cmd = decode_end_effector(value)
            except EndEffectorRefused as exc:
                reason = f"malformed:{exc.reason}"
        if reason is None:
            out.append(("end_effector", cmd))
        else:
            self._drop(f"end_effector:{reason}")
            self.end_effector_dropped = {"id": end_effector_id(value), "reason": reason}
        return self._finish(out, now)

    def note_invalid_input(self, port: str, error: str, now: float) -> Outputs:
        self._drop(f"malformed {port}: {error}")
        return []

    def tick(self, now: float) -> Outputs:
        return self._finish(self._resend(now), now, heartbeat=True)


# ---------------------------------------------------------------- dora node

def _json_array(obj) -> pa.Array:
    return pa.array(list(json.dumps(obj).encode("utf-8")), type=pa.uint8())


def send_all(node, outputs: Outputs) -> None:
    for port, msg in outputs:
        if port in ("joint_setpoint", "joint_trajectory", "end_effector"):
            data = encode(msg)
        else:
            data = _json_array(msg)
        if port == "joint_setpoint":
            node.send_output("joint_setpoint", data)
        elif port == "joint_trajectory":
            node.send_output("joint_trajectory", data)
        elif port == "end_effector":
            node.send_output("end_effector", data)
        elif port == "stop":
            node.send_output("stop", data)
        elif port == "estop":
            node.send_output("estop", data)
        elif port == "release":
            node.send_output("release", data)
        elif port == "halt":
            node.send_output("halt", data)
        elif port == "gate_status":
            node.send_output("gate_status", data)


def handle_event(node, gate: ArmGate, event: dict, now: float) -> None:
    input_id = event["id"]
    out: Outputs = []
    if input_id == "setpoint_in":
        try:
            out = gate.on_setpoint(decode_setpoint(event["value"]), now)
        except ContractError as exc:
            out = gate.note_invalid_input(input_id, str(exc), now)
    elif input_id == "trajectory_in":
        try:
            out = gate.on_trajectory(decode_trajectory(event["value"]), now)
        except ContractError as exc:
            out = gate.note_invalid_input(input_id, str(exc), now)
    elif input_id == "end_effector_in":
        out = gate.on_end_effector(event["value"], now)
    elif input_id == "stop_request":
        try:
            sid, cancel = decode_stop_request(event["value"])
        except ContractError as exc:
            print(f"[Gate] malformed stop_request treated as a stop: {exc}")
            sid, cancel = MALFORMED_STOP, None
        out = gate.on_stop_request(sid, now, cancel)
    elif input_id == "estop_request":
        reason, cancel = decode_estop_request(event["value"])  # never raises: bad message = estop
        out = gate.on_estop_request(reason, now, cancel)
    elif input_id == "release_request":
        try:
            out = gate.on_release_request(decode_request(event["value"]), now)
        except ContractError as exc:
            out = gate.note_invalid_input(input_id, str(exc), now)  # a bad release never unlatches
    elif input_id == "arm_status":
        try:
            out = gate.on_arm_status(decode_status(event["value"]), now)
        except ContractError as exc:
            print(f"[Gate] arm_status ignored: {exc}")
    elif input_id == "tick":
        out = gate.tick(now)
    send_all(node, out)


def run(node, gate: ArmGate, events: Optional[Iterable[dict]] = None,
        clock: Callable[[], float] = time.monotonic) -> None:
    for event in node if events is None else events:
        etype = event["type"]
        if etype == "INPUT":
            try:
                handle_event(node, gate, event, clock())
            except Exception as exc:  # noqa: BLE001 - one bad event must not end the gate
                print(f"[Gate] error handling {event.get('id')}: {exc}")
                traceback.print_exc()
        elif etype == "INPUT_CLOSED":
            send_all(node, gate.on_input_closed(event["id"], clock()))
        elif etype == "NODE_FAILED":
            for port in event.get("affected_input_ids") or []:
                send_all(node, gate.on_input_closed(port, clock()))
        elif etype == "STOP":
            print("[Gate] stopping")
            break


def main():
    mode = os.environ.get("ARM_GATE_MODE", "local")
    if mode not in MODE_CHOICES:
        raise SystemExit(f"[Gate] ARM_GATE_MODE must be one of {MODE_CHOICES}, got {mode!r}")
    path = os.environ.get("ROBOT_DESCRIPTION")
    if not path:
        raise SystemExit("[Gate] ROBOT_DESCRIPTION (the arm description) is required: joints are checked by name")
    from dora_moveit.description.arm import load_arm_description

    desc = load_arm_description(Path(path))
    lower = {c.name: np.array([j.lower for j in c.joints], dtype=float) for c in desc.chains}
    upper = {c.name: np.array([j.upper for j in c.joints], dtype=float) for c in desc.chains}
    gate = ArmGate(mode, chain_spec(desc), lower, upper)
    print(f"[Gate] arm {desc.name}: chains {list(gate.spec)}; mode {mode}")

    from dora import Node

    run(Node(), gate)


if __name__ == "__main__":
    main()
