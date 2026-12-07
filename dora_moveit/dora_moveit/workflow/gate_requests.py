"""stop / estop / release through the safety gate, shared by MoveGroup and DualMoveGroup.

Outputs ``stop_request`` ``{"id", "cancel_through"?}``, ``estop_request`` ``{"reason", "cancel_through"?}``,
``release_request`` ``{"id"}``; input ``gate_status`` (docs/ARM_CONTROLLER_CONTRACT.md, Core side). The gate
forwards a request id unchanged and reports the adapter's last ``arm_status`` in ``gate_status.adapter``, so a stop
is confirmed when that shows our id as ``confirmed``. ``cancel_through`` is the newest plan request id this group
sent (``self._last_request_id``, when the class keeps one); without one the key is left out.
"""

from __future__ import annotations

import itertools
import json
import os
from typing import Optional

from dora_moveit.controller.messages import encode_request
from dora_moveit.safety.request_messages import encode_estop_request, encode_stop_request

_request_counter = itertools.count(1)


def request_id(kind: str) -> str:
    """An id unique in this process and across calls (the gate and the adapter match answers by id)."""
    return f"mg-{kind}-{os.getpid()}-{next(_request_counter)}"


def _decode_json(value) -> dict:
    if hasattr(value, "to_pylist"):
        raw = bytes(value.to_pylist())
    else:
        raw = bytes(value)
    return json.loads(raw.decode("utf-8"))


class GateRequests:
    """Mixin: needs ``self._node`` and ``self._poll_until(condition, timeout)``."""

    _gate_status: Optional[dict] = None
    _gate_status_count = 0  # gate_status messages received so far

    def _handle_gate_status(self, event) -> None:
        status = _decode_json(event["value"])
        if not isinstance(status, dict):
            raise ValueError("gate_status: expected a JSON object")
        self._gate_status = status
        self._gate_status_count += 1

    def _drop_pending_motion(self, kind: str) -> None:
        """Hook for stop() / estop() (``kind``), called before the request goes out: end the motion this group
        still waits for, as not succeeded; one that has not sent its plan request yet sends none after the stop.
        Nothing to do here."""

    def gate_status(self) -> Optional[dict]:
        """The latest ``gate_status`` message (None before the first)."""
        return self._gate_status

    def _adapter_stop(self) -> Optional[dict]:
        adapter = (self._gate_status or {}).get("adapter") or {}
        stop = adapter.get("stop")
        return stop if isinstance(stop, dict) else None

    def stop(self, wait: bool = True, timeout: float = 3.0, id: Optional[str] = None) -> bool:
        """Stop the arm: send ``stop_request`` and wait until the adapter confirms it is still.

        Returns True when the adapter reports this stop ``confirmed``; False when it reports ``failed`` or no
        answer arrives within ``timeout`` s. With ``wait=False`` the request is sent and True is returned. ``id``
        is the request id to send (the gate forwards it unchanged); without one a process-unique id is made.

        The stop also cancels every motion this group asked for before it: the request carries ``cancel_through``
        (the newest plan request id sent), and the executor never runs a trajectory with that id or an earlier one,
        so a plan still in the planner (``go(wait=False)``) or a Cartesian trajectory not yet at the executor does
        not run when it arrives after the stop. MoveGroup ends the motion it still waits for at once, as not
        succeeded: one that has not sent its plan request yet (a pose target still waiting for its IK) or whose plan
        is still in the planner ends as a failed plan and a late answer to it is ignored. A motion asked for after
        the stop runs as usual.
        """
        self._drop_pending_motion("stop")
        rid = id if id is not None else request_id("stop")
        self._node.send_output("stop_request", encode_stop_request(rid, getattr(self, "_last_request_id", None)))
        if not wait:
            return True
        answer = {}

        def answered() -> bool:
            stop = self._adapter_stop()
            if stop is not None and stop.get("id") == rid and stop.get("state") in ("confirmed", "failed"):
                answer["state"] = stop["state"]
                return True
            return False

        self._poll_until(answered, timeout=timeout)
        return answer.get("state") == "confirmed"

    def estop(self, reason: str = "move_group") -> None:
        """Emergency stop: send ``estop_request``. The gate latches until ``release()``.

        Like ``stop()``, it cancels every motion this group asked for before it, so none of them runs after the
        release.
        """
        self._drop_pending_motion("estop")
        self._node.send_output("estop_request", encode_estop_request(reason, getattr(self, "_last_request_id", None)))

    def release(self, timeout: float = 3.0, wait: bool = True) -> bool:
        """Clear the estop latch: send ``release_request`` and wait for a ``gate_status`` with ``latched`` false.

        Only a gate_status received after the request counts. Returns False when the gate is still latched after
        ``timeout`` s (for example the adapter refused the release). With ``wait=False`` the request is sent and
        True is returned (``gate_status()`` shows the outcome later). The arm does not resume an earlier motion.
        """
        rid = request_id("release")
        seen = self._gate_status_count
        self._node.send_output("release_request", encode_request(rid))
        if not wait:
            return True

        def unlatched() -> bool:
            return (self._gate_status_count > seen and self._gate_status is not None
                    and self._gate_status.get("latched") is False)

        return self._poll_until(unlatched, timeout=timeout)
