"""Gripper commands through the safety gate, for MoveGroup.

Output ``end_effector_request`` ``{"id", "position", "effort"}`` (position 1 = open, 0 = closed, both in [0, 1];
``effort`` null for the adapter's default); the gate forwards it to the adapter as ``end_effector``. The gripper's
state arrives in ``gate_status.adapter.end_effector``, and a command the gate dropped in
``gate_status.end_effector_dropped`` (docs/ARM_CONTROLLER_CONTRACT.md). Commands are matched to answers by id.
"""

from __future__ import annotations

import collections
import json
import math
from typing import Optional

import pyarrow as pa

from dora_moveit.controller.messages import EE_REFUSED_PREFIX, EndEffectorRefused, decode_end_effector
from dora_moveit.workflow.gate_requests import GateRequests, request_id

GATE_STATUS_WAIT_S = 1.0  # how long set_gripper waits for a first gate_status that carries an adapter report


class GripperRequests(GateRequests):
    """Mixin: needs ``self._node``, ``self._poll_until(condition, timeout)`` and ``self.last_error``."""

    _ee_seen_ids: Optional[collections.deque] = None  # ids the adapter reported, newest last

    def _handle_gate_status(self, event) -> None:
        super()._handle_gate_status(event)
        ee = self.gripper_state()
        if ee is not None and isinstance(ee.get("id"), str):
            if self._ee_seen_ids is None:
                self._ee_seen_ids = collections.deque(maxlen=16)
            if ee["id"] not in self._ee_seen_ids:
                self._ee_seen_ids.append(ee["id"])

    def gripper_state(self) -> Optional[dict]:
        """The latest ``gate_status.adapter.end_effector``, or None (no gripper reported)."""
        adapter = (self._gate_status or {}).get("adapter")
        ee = adapter.get("end_effector") if isinstance(adapter, dict) else None
        return ee if isinstance(ee, dict) else None

    def _has_adapter_report(self) -> bool:
        return isinstance((self._gate_status or {}).get("adapter"), dict)

    @staticmethod
    def _check_values(command: dict) -> Optional[str]:
        """The contract's reason (``format``, ``not_finite``, ``out_of_range``) when the adapter would refuse."""
        try:
            decode_end_effector(json.dumps(command).encode("utf-8"))
        except EndEffectorRefused as exc:
            return exc.reason
        return None

    def send_gripper(self, position: float, effort: Optional[float] = None) -> Optional[str]:
        """Send a gripper command; returns its id (and clears ``last_error``), or None (nothing sent,
        ``last_error`` says why) when the values break the contract (``end_effector_refused:<reason>``), no gripper
        is reported (``no_end_effector``) or the gate is latched (``end_effector_dropped:estop_latched``)."""
        rid = request_id("ee")
        command = {"id": rid, "position": position, "effort": effort}
        reason = self._check_values(command)
        if reason is not None:
            self.last_error = EE_REFUSED_PREFIX + reason
            return None
        if self.gripper_state() is None:
            self.last_error = "no_end_effector"
            return None
        if (self._gate_status or {}).get("latched") is True:
            self.last_error = "end_effector_dropped:estop_latched"
            return None
        self._node.send_output("end_effector_request",
                               pa.array(list(json.dumps(command).encode("utf-8")), type=pa.uint8()))
        self.last_error = ""
        return rid

    def gripper_result(self, rid: str) -> Optional[str]:
        """The outcome of command ``rid``, or None while it is still going.

        ``"refused"`` (the gate dropped it, or the adapter refused it), ``"reached"``, ``"blocked"`` or ``"failed"``
        (the adapter's end state, with ``last_error`` its ``fault``, e.g. ``"stopped"`` or ``"estop"``, or
        ``"end_effector_failed"`` when it gives none; also ``"failed"`` with ``last_error`` ``"superseded"`` when a
        newer command replaced it).
        """
        dropped = (self._gate_status or {}).get("end_effector_dropped")
        if isinstance(dropped, dict) and dropped.get("id") == rid:
            self.last_error = f"end_effector_dropped:{dropped.get('reason')}"
            return "refused"
        ee = self.gripper_state()
        if ee is None:
            return None
        if ee.get("id") == rid:
            fault = ee.get("fault")
            if isinstance(fault, str) and fault.startswith(EE_REFUSED_PREFIX):
                self.last_error = fault
                return "refused"
            if ee.get("state") == "failed":
                self.last_error = fault if isinstance(fault, str) and fault else "end_effector_failed"
                return "failed"
            if ee.get("state") in ("reached", "blocked"):
                return ee["state"]
            return None
        if isinstance(ee.get("id"), str) and rid in (self._ee_seen_ids or ()):
            self.last_error = "superseded"
            return "failed"
        return None

    def set_gripper(self, position: float, effort: Optional[float] = None, wait: bool = True,
                    timeout: float = 10.0) -> str:
        """Move the gripper to ``position`` (1 open, 0 closed) with ``effort`` (None: the adapter's default).

        Returns ``"reached"``, ``"blocked"`` (stopped short of the target and holding: a normal end of a close),
        ``"failed"`` or ``"refused"`` (``last_error`` says why; ``"end_effector_timeout"`` when no end state
        arrives within ``timeout`` s); ``"sent"`` with ``wait=False``. ``last_error`` is "" after ``sent``,
        ``reached`` or ``blocked``. Before the first gate report it waits for one, at most ``GATE_STATUS_WAIT_S``
        and never longer than ``timeout``.
        """
        if not self._has_adapter_report():
            self._poll_until(self._has_adapter_report, timeout=min(timeout, GATE_STATUS_WAIT_S))
        rid = self.send_gripper(position, effort)
        if rid is None:
            return "refused"
        if not wait:
            return "sent"
        outcome = {}

        def finished() -> bool:
            outcome["result"] = self.gripper_result(rid)
            return outcome["result"] is not None

        if not self._poll_until(finished, timeout=timeout):
            self.last_error = "end_effector_timeout"
            return "failed"
        if outcome["result"] in ("reached", "blocked"):
            self.last_error = ""
        return outcome["result"]

    def open_gripper(self, effort: Optional[float] = None, wait: bool = True, timeout: float = 10.0) -> str:
        """``set_gripper(1.0, ...)``."""
        return self.set_gripper(1.0, effort, wait, timeout)

    def close_gripper(self, effort: Optional[float] = None, wait: bool = True, timeout: float = 10.0) -> str:
        """``set_gripper(0.0, ...)``."""
        return self.set_gripper(0.0, effort, wait, timeout)
