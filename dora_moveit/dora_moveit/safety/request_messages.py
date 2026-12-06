"""``stop_request`` and ``estop_request``: what an app sends the safety gate (port types 2.1).

``stop_request`` is ``{"id"}`` and ``estop_request`` ``{"reason"}``, as the adapter's ``stop`` and ``estop``; either
may also carry ``cancel_through``, an int >= 0: the app's newest plan request id (``null`` is the same as absent).
The gate passes it on in its ``halt``, and the executor never runs a trajectory whose request id is at or below it,
so a plan that finishes after the stop never runs. The adapter still gets ``stop {"id"}`` and ``estop {"reason"}``
only.

``decode_stop_request`` raises ``ContractError`` on anything off-format, as ``decode_request`` does;
``decode_estop_request`` never raises: a bad emergency-stop request is still an emergency stop.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import pyarrow as pa

from dora_moveit.controller.messages import (
    DEFAULT_ESTOP_REASON,
    MALFORMED_ESTOP,
    ContractError,
    _bytes_array,
    _loads,
    _obj,
    _str,
)


def _with_cancel(msg: dict, cancel_through: Optional[int]) -> dict:
    return msg if cancel_through is None else {**msg, "cancel_through": cancel_through}


def _valid_cancel(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def encode_stop_request(id: str, cancel_through: Optional[int] = None) -> pa.Array:
    """``{"id"}``, or ``{"id", "cancel_through"}`` when ``cancel_through`` is given."""
    return _bytes_array(_with_cancel({"id": id}, cancel_through))


def decode_stop_request(value) -> Tuple[str, Optional[int]]:
    """The id and the ``cancel_through`` (None when absent or null) of a ``stop_request``."""
    d = _obj(_loads(value, "stop_request"), "stop_request", ("id",), ("cancel_through",))
    sid = _str(d["id"], "stop_request.id")
    if d.get("cancel_through") is None:
        return sid, None
    if not _valid_cancel(d["cancel_through"]):
        raise ContractError(f"stop_request.cancel_through: expected an integer >= 0, got {d['cancel_through']!r}")
    return sid, d["cancel_through"]


def encode_estop_request(reason: str, cancel_through: Optional[int] = None) -> pa.Array:
    """``{"reason"}``, or ``{"reason", "cancel_through"}`` when ``cancel_through`` is given."""
    return _bytes_array(_with_cancel({"reason": reason}, cancel_through))


def decode_estop_request(value) -> Tuple[str, Optional[int]]:
    """The reason and the ``cancel_through`` (None when absent or null) of an ``estop_request``. Never raises:
    anything malformed, including a bad ``cancel_through``, is ``("malformed_estop", None)``; no reason (or an empty
    one) is ``"estop"``."""
    try:
        d = _loads(value, "estop_request")
        if not isinstance(d, dict) or set(d) - {"reason", "cancel_through"}:
            return MALFORMED_ESTOP, None
        cancel = d.get("cancel_through")  # absent or null: None
        if cancel is not None and not _valid_cancel(cancel):
            return MALFORMED_ESTOP, None
        reason = d.get("reason", DEFAULT_ESTOP_REASON)
        if not isinstance(reason, str):
            return MALFORMED_ESTOP, None
        return reason or DEFAULT_ESTOP_REASON, cancel
    except Exception:  # noqa: BLE001 - a bad estop request must still stop the arm
        return MALFORMED_ESTOP, None
