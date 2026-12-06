"""Gripper logic of an arm adapter (docs/ARM_CONTROLLER_CONTRACT.md, ``end_effector`` input), pure and without I/O.

``GripperCore`` turns gripper commands, stop/estop requests, hardware faults and position measurements into the
``end_effector`` field of ``arm_status`` and the position the hardware should go to. An adapter feeds it and drives
the gripper to ``command()``. Positions are in [0, 1], 1 fully open.

Rules: the latest command wins; a refused command is refused whole and the gripper holds where it is; a stop or an
estop ends a command that is still ``moving`` as ``failed`` (``stopped`` / ``estop``) and the gripper holds, it never
opens; a finished command (``reached``, ``blocked``) keeps its state.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple

from dora_moveit.controller.messages import (
    EE_REFUSED_PREFIX,
    EndEffectorRefused,
    EndEffectorState,
    decode_end_effector,
    end_effector_id,
)

_EPS = 1e-9


class GripperCore:
    def __init__(self, initial_position: float, reached_tol: float = 0.02, stall_eps: float = 0.005,
                 stall_s: float = 0.3):
        self.reached_tol, self.stall_eps, self.stall_s = reached_tol, stall_eps, stall_s
        self._pos = float(initial_position)
        self._hold = float(initial_position)
        self._target: Optional[float] = None
        self._id: Optional[str] = None
        self._effort: Optional[float] = None
        self._state = "idle"
        self._fault: Optional[str] = None
        self._t_cmd = 0.0
        self._history: Deque[Tuple[float, float]] = deque()

    # ------------------------------------------------------------ inputs

    def on_command(self, value, now: float, latched: bool) -> None:
        try:
            cmd = decode_end_effector(value)
        except EndEffectorRefused as exc:
            self._refuse(end_effector_id(value), exc.reason)
            return
        if latched:
            self._refuse(cmd.id, "estop_latched")
            return
        self._target, self._id, self._effort = cmd.position, cmd.id, cmd.effort
        self._state, self._fault = "moving", None
        self._t_cmd = now
        self._history.clear()
        self._history.append((now, self._pos))

    def on_stop(self, now: float) -> None:
        self._end_moving("stopped")

    def on_estop(self, now: float) -> None:
        self._end_moving("estop")

    def on_hardware_fault(self, reason: str, now: float) -> None:
        self._state, self._fault = "failed", reason
        self._target, self._hold = None, self._pos

    def on_measure(self, position: float, now: float) -> None:
        self._pos = float(position)
        if self._state == "idle" or self._state == "failed":
            self._hold = self._pos
            return
        if self._state != "moving":
            return
        self._history.append((now, self._pos))
        if abs(self._pos - self._target) <= self.reached_tol:
            self._state, self._hold = "reached", self._target
            return
        if now - self._t_cmd < self.stall_s - _EPS:
            return
        recent = [p for t, p in self._history if t >= now - self.stall_s - _EPS]
        while self._history and self._history[0][0] < now - self.stall_s - _EPS:
            self._history.popleft()
        if max(recent) - min(recent) < self.stall_eps:
            self._state, self._hold = "blocked", self._pos

    # ------------------------------------------------------------ outputs

    def command(self) -> float:
        """The position the hardware should go to: the target while moving, else the hold."""
        return self._target if self._state == "moving" else self._hold

    @property
    def effort(self) -> Optional[float]:
        """The last accepted command's effort (``None``: the adapter's default)."""
        return self._effort

    def status(self) -> EndEffectorState:
        return EndEffectorState("gripper", self._pos, self._target, self._id, self._state, self._fault)

    # ------------------------------------------------------------ internals

    def _refuse(self, id: Optional[str], reason: str) -> None:
        self._state, self._fault = "failed", EE_REFUSED_PREFIX + reason
        self._id, self._target, self._hold = id, None, self._pos

    def _end_moving(self, fault: str) -> None:
        if self._state == "moving":
            self._state, self._fault = "failed", fault
            self._hold, self._target = self._pos, None
