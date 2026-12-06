"""State machine of a setpoint-mode adapter node (docs/ARM_CONTROLLER_CONTRACT.md); it never touches hardware.

An adapter feeds it measurements (``on_state``) and the contract's inputs (``on_setpoint``, ``on_stop``,
``on_estop``, ``on_release``, ``on_upstream_lost``) and its own faults (``on_fault``). ``command(now)`` says what to
send to the motors; ``status(now)`` is the ``arm_status`` to report. ``now`` is a monotonic clock in seconds, the
same clock for every call.

Rules:

- Before the first measurement ``command`` is ``hold`` with no target: send nothing. After it, and until the first
  valid setpoint, hold the first measured position.
- A setpoint is refused as a whole when its names do not match the description, a value is not finite or a value
  is outside ``[lower, upper]``: ``fault = "setpoint_refused:<names|not_finite|limits>"``, not latched. A tracking
  adapter then holds the current measured position. The next valid setpoint clears a fault that does not latch.
- A setpoint older than its ``expires_in`` makes the adapter hold the position measured at that moment.
- ``stop``: hold the current measured position, ``stop = (id, issued)``; ``confirmed`` once the arm is still,
  ``failed`` if it is not within ``stop_confirm_timeout_s``. While the stop is ``issued`` every setpoint is dropped:
  not followed, not refused (no fault), and the stop goes on (``stop_pending``). Inputs can arrive out of order, so
  such a setpoint may have been sent before the stop. Once the stop is ``confirmed`` or ``failed`` setpoints are
  followed again; the setpoint from before the stop is not resumed. A repeated ``stop`` with the id of the current
  stop, while the adapter still holds for it (``issued`` or ``confirmed``, no setpoint followed since), changes
  nothing: the gate re-sends a stop until it is answered.
- ``estop`` and a latching fault: ``estop = (reason, issued)``, ``command`` is ``estop``; ``confirmed`` once still.
  While latched every setpoint is dropped without a fault. Only ``release`` clears the latch: then hold the
  current measured position, ``release = (id, done)``. A release with nothing latched is ``done`` and changes
  nothing.
- The source of ``joint_setpoint``, ``joint_trajectory`` or ``estop`` ending is a stop with id
  ``"upstream_lost:<port>"``.

Still (D2): every joint's velocity is below ``stop_velocity``; a joint whose velocity is unknown instead moved
less than ``still_position_eps`` within ``still_window_s``. Only measurements taken at or after the stop count.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Literal, Mapping, Optional, Tuple

import numpy as np

from dora_moveit.controller.messages import (
    CONTRACT_VERSION,
    DEFAULTS,
    Ack,
    ArmStatus,
    ContractDefaults,
    ContractError,
    EstopState,
    Setpoint,
    order_by_description,
)

UPSTREAM_PORTS = ("joint_setpoint", "joint_trajectory", "estop")
UPSTREAM_LOST_PREFIX = "upstream_lost:"
REFUSED_PREFIX = "setpoint_refused:"

Positions = Dict[str, np.ndarray]


@dataclass
class AdapterCommand:
    """What the adapter sends to its motors.

    ``hold``: stay at ``target`` (the measured position on entering the hold; ``None`` before the first
    measurement: send nothing). ``track``: go to ``target``, the latest valid setpoint. ``estop``: the adapter's
    fastest stop; the reference stand-ins treat it as ``hold`` at ``target``.
    """

    kind: Literal["hold", "track", "estop"]
    target: Optional[Positions]


def _copy(q: Optional[Mapping[str, np.ndarray]]) -> Optional[Positions]:
    return None if q is None else {c: np.array(v, dtype=float) for c, v in q.items()}


class SetpointAdapterCore:
    def __init__(self, spec: Dict[str, Tuple[str, ...]], lower: Dict[str, np.ndarray],
                 upper: Dict[str, np.ndarray], defaults: ContractDefaults = DEFAULTS):
        self.spec = {c: tuple(names) for c, names in spec.items()}
        self.lower = {c: np.asarray(lower[c], dtype=float) for c in self.spec}
        self.upper = {c: np.asarray(upper[c], dtype=float) for c in self.spec}
        self.defaults = defaults

        self._q: Optional[Positions] = None
        self._v: Dict[str, np.ndarray] = {}  # per chain; NaN where the velocity is unknown
        self._t_state: Optional[float] = None
        self._history: Deque[Tuple[float, Positions]] = deque()

        self._kind = "hold"
        self._target: Optional[Positions] = None
        self._sp_received: Optional[float] = None
        self._sp_expires_in = 0.0
        self._not_before = -math.inf  # setpoints received earlier than the last release are dropped

        self._stop: Optional[Ack] = None
        self._stop_t = 0.0
        self._stop_holding = False  # the adapter still holds for self._stop (no setpoint followed since)
        self._estop: Optional[EstopState] = None
        self._estop_t = 0.0
        self._release: Optional[Ack] = None
        self._fault: Optional[str] = None
        self._fault_latched = False

    # ------------------------------------------------------------ inputs

    @property
    def latched(self) -> bool:
        return self._estop is not None

    def stop_pending(self, now: float) -> bool:
        """A stop is ``issued`` at ``now``: setpoints and trajectories that arrive now are dropped, not followed."""
        self._update(now)
        return self._stop_pending()

    def on_state(self, q: Mapping[str, np.ndarray], v: Mapping[str, Optional[np.ndarray]], now: float) -> None:
        self._q = _copy(q)
        self._v = {}
        for c, qc in self._q.items():
            vc = v.get(c)
            if vc is None:
                self._v[c] = np.full(len(qc), np.nan)
            else:
                self._v[c] = np.array([np.nan if x is None else x for x in vc], dtype=float)
        self._t_state = now
        self._history.append((now, self._q))
        # keep the newest sample at least one window old, and everything after it
        horizon = now - self.defaults.still_window_s
        while len(self._history) > 1 and self._history[1][0] <= horizon:
            self._history.popleft()
        if self._target is None and self._kind == "hold":
            self._target = _copy(self._q)
        self._update(now)

    def on_setpoint(self, sp: Setpoint, now: float) -> None:
        self._update(now)
        if self.latched or self._stop_pending() or now < self._not_before:
            return
        try:
            q = order_by_description(sp.chains, self.spec)
        except ContractError:
            self.refuse("names", now)
            return
        if not all(np.all(np.isfinite(v)) for v in q.values()):
            self.refuse("not_finite", now)
            return
        if any(np.any(q[c] < self.lower[c]) or np.any(q[c] > self.upper[c]) for c in q):
            self.refuse("limits", now)
            return
        if not self._fault_latched:
            self._fault = None
        self._stop_holding = False
        self._kind, self._target = "track", q
        self._sp_received, self._sp_expires_in = now, sp.expires_in

    def refuse(self, reason: str, now: float) -> None:
        """Refuse a setpoint (also one the adapter could not decode): report it, stop following. Dropped instead,
        with no fault, while latched or while a stop is ``issued``."""
        self._update(now)
        if self.latched or self._stop_pending():
            return
        self._fault = REFUSED_PREFIX + reason
        if self._kind == "track":
            self._hold()

    def hold(self, now: float) -> None:
        """Hold the current measured position now (no-op while latched: the estop's hold stays)."""
        self._update(now)
        if not self.latched:
            self._hold()

    def on_stop(self, id: str, now: float) -> None:
        self._update(now)
        if self.is_repeated_stop(id):
            return  # the same stop again (re-sent): the hold, its timer and its answer stay
        self._stop, self._stop_t = Ack(id, "issued"), now
        self._stop_holding = True
        if not self.latched:  # while latched the estop's hold target stays
            self._hold()

    def is_repeated_stop(self, id: str) -> bool:
        """``id`` is the current stop's, which is ``issued`` or ``confirmed`` and still held for."""
        s = self._stop
        return s is not None and s.id == id and self._stop_holding and s.state in ("issued", "confirmed")

    def on_estop(self, reason: str, now: float) -> None:
        self._update(now)
        if self.latched:
            return  # already latched: the first reason stays
        self._estop, self._estop_t = EstopState(reason, "issued"), now
        self._hold()

    def on_fault(self, reason: str, latch: bool, now: float) -> None:
        self._update(now)
        self._fault = reason
        if latch:
            self._fault_latched = True
            self.on_estop(reason, now)

    def on_release(self, id: str, now: float) -> None:
        self._update(now)
        self._release = Ack(id, "done")
        if not self.latched:
            return
        self._estop = None
        if self._fault_latched:
            self._fault, self._fault_latched = None, False
        self._not_before = now
        self._hold()

    def on_upstream_lost(self, port: str, now: float) -> None:
        if port in UPSTREAM_PORTS:
            self.on_stop(UPSTREAM_LOST_PREFIX + port, now)

    # ------------------------------------------------------------ outputs

    def command(self, now: float) -> AdapterCommand:
        self._update(now)
        if self._q is None:
            return AdapterCommand("hold", None)
        if self.latched:
            return AdapterCommand("estop", _copy(self._target))
        return AdapterCommand(self._kind, _copy(self._target))

    def status(self, now: float, mode: str = "setpoint", enabled: bool = True) -> ArmStatus:
        """The ``arm_status`` now. ``stamp`` is ``now``; an adapter replaces it with ``time.time()`` when sending."""
        self._update(now)
        return ArmStatus(stamp=now, contract=CONTRACT_VERSION, mode=mode, timing=None, enabled=enabled,
                         estop=self._estop, stop=self._stop, release=self._release, execution=None,
                         fault=self._fault)

    # ------------------------------------------------------------ internals

    def _stop_pending(self) -> bool:
        return self._stop is not None and self._stop.state == "issued" and self._stop_holding

    def _hold(self) -> None:
        """Hold the current measured position (nothing yet measured: send nothing)."""
        self._kind, self._target = "hold", _copy(self._q)
        self._sp_received = None

    def _update(self, now: float) -> None:
        d = self.defaults
        if self._kind == "track" and self._sp_received is not None and now - self._sp_received > self._sp_expires_in:
            self._hold()
        if self._estop is not None and self._estop.state == "issued" and self._still_since(self._estop_t):
            self._estop = EstopState(self._estop.reason, "confirmed")
        if self._stop is not None and self._stop.state == "issued":
            if self._still_since(self._stop_t):
                self._stop = Ack(self._stop.id, "confirmed")
            elif now - self._stop_t > d.stop_confirm_timeout_s:
                self._stop = Ack(self._stop.id, "failed")

    def _still_since(self, t0: float) -> bool:
        """The latest measurement, taken at or after ``t0``, says the arm is still (D2)."""
        if self._q is None or self._t_state is None or self._t_state < t0:
            return False
        d = self.defaults
        unknown = {c: np.isnan(v) for c, v in self._v.items()}
        for c, v in self._v.items():
            known = ~unknown[c]
            if np.any(np.abs(v[known]) >= d.stop_velocity):
                return False
        if not any(np.any(u) for u in unknown.values()):
            return True
        # position test for the joints without a velocity: the window must be covered by samples
        anchor = self._history[0][0]
        if anchor > self._t_state - d.still_window_s:
            return False
        for _, q in self._history:
            for c, u in unknown.items():
                if np.any(np.abs(q[c][u] - self._q[c][u]) >= d.still_position_eps):
                    return False
        return True
