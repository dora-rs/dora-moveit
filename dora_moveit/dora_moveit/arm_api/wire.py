"""arm_api wire format: request parsing, the reply envelope and the command table (pure, no numpy)."""

import json
import math
import re
from typing import Any, Dict, NamedTuple, Optional, Tuple

from dora_moveit.arm_api import WIRE_MAJOR

OPERATOR = "operator"
APP = "app"

REQ_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

RESULTS = ("ok", "bad_request", "not_allowed", "estop_active", "gate_unknown", "busy", "refused", "not_active",
           "not_found")
MOTION_CMDS = ("move_named", "move_joints", "move_pose", "move_relative")
GRIPPER_CMDS = ("gripper", "gripper_open", "gripper_close")
GATED_CMDS = MOTION_CMDS + GRIPPER_CMDS
OPERATOR_ONLY = ("release",)


class CommandSpec(NamedTuple):
    ports: Tuple[str, ...]
    params: Dict[str, str]


_BOTH = (APP, OPERATOR)
_MOTION_COMMON = {
    "plan_only": "bool, default false",
    "motion_id": "string 1-64 of [A-Za-z0-9_-], default the request id",
    "chain": "string, the commandable chain",
}
_GRIPPER_COMMON = {
    "effort": "number 0..1, optional",
    "motion_id": "string 1-64 of [A-Za-z0-9_-], default the request id",
}

COMMANDS: Dict[str, CommandSpec] = {
    "capabilities": CommandSpec(_BOTH, {}),
    "status": CommandSpec(_BOTH, {}),
    "motion": CommandSpec(_BOTH, {"motion_id": "string 1-64 of [A-Za-z0-9_-], required"}),
    "move_named": CommandSpec(_BOTH, {"name": "string, a named pose, required", **_MOTION_COMMON}),
    "move_joints": CommandSpec(_BOTH, {
        "positions": "list of numbers (rad) in description order",
        "joints": "object {joint name: rad}, instead of positions",
        **_MOTION_COMMON}),
    "move_pose": CommandSpec(_BOTH, {
        "position": "[x, y, z] metres, base frame, required",
        "orientation": "[x, y, z, w] quaternion, optional",
        **_MOTION_COMMON}),
    "move_relative": CommandSpec(_BOTH, {
        "dx": "number (m), base frame, default 0", "dy": "number (m), base frame, default 0",
        "dz": "number (m), base frame, default 0", **_MOTION_COMMON}),
    "gripper": CommandSpec(_BOTH, {"position": "number 0..1, required", **_GRIPPER_COMMON}),
    "gripper_open": CommandSpec(_BOTH, dict(_GRIPPER_COMMON)),
    "gripper_close": CommandSpec(_BOTH, dict(_GRIPPER_COMMON)),
    "stop": CommandSpec(_BOTH, {"motion_id": "string, an active motion, optional"}),
    "estop": CommandSpec(_BOTH, {"reason": "string, optional"}),
    "release": CommandSpec((OPERATOR,), {}),
}


class BadRequest(Exception):
    """A request that is not a valid arm_api request; ``obj`` is the decoded JSON value, or None."""

    def __init__(self, reason: str, obj: Any = None):
        super().__init__(reason)
        self.reason = reason
        self.obj = obj


def _refuse_constant(token: str):
    raise ValueError(f"{token} is not allowed")


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _number_list(value: Any, length: Optional[int] = None) -> bool:
    return isinstance(value, list) and (length is None or len(value) == length) and all(_is_number(v) for v in value)


def _check_fields(obj: dict, cmd: str) -> None:
    def fail(msg: str):
        raise BadRequest(msg, obj)

    def present(key: str) -> bool:
        return obj.get(key) is not None

    def need(key: str, ok, what: str, required: bool = False) -> None:
        if not present(key):
            if required:
                fail(f"missing {key}")
            return
        if not ok(obj[key]):
            fail(f"{key} must be {what}")

    is_id = lambda v: isinstance(v, str) and REQ_ID_RE.fullmatch(v) is not None
    need("id", is_id, "1-64 of [A-Za-z0-9_-]")
    if cmd in ("motion", *GATED_CMDS, "stop"):
        need("motion_id", is_id, "1-64 of [A-Za-z0-9_-]", required=cmd == "motion")
    if cmd in MOTION_CMDS:
        need("plan_only", lambda v: isinstance(v, bool), "a boolean")
        need("chain", lambda v: isinstance(v, str), "a string")
    if cmd == "move_named":
        need("name", lambda v: isinstance(v, str), "a string", required=True)
    elif cmd == "move_joints":
        if present("positions") == present("joints"):
            fail("exactly one of positions and joints is required")
        need("positions", _number_list, "a list of numbers")
        need("joints", lambda v: isinstance(v, dict) and all(isinstance(k, str) and _is_number(x)
                                                             for k, x in v.items()), "an object of numbers")
    elif cmd == "move_pose":
        need("position", lambda v: _number_list(v, 3), "a list of 3 numbers", required=True)
        need("orientation", lambda v: _number_list(v, 4), "a list of 4 numbers")
    elif cmd == "move_relative":
        for key in ("dx", "dy", "dz"):
            need(key, _is_number, "a finite number")
    elif cmd == "gripper":
        need("position", _is_number, "a finite number", required=True)
    if cmd in GRIPPER_CMDS:
        need("effort", _is_number, "a finite number")


def parse_request(raw: bytes) -> dict:
    """Decode and type-check one request datagram. Raises ``BadRequest``; never any other exception."""
    obj: Any = None
    try:
        try:
            obj = json.loads(raw.decode("utf-8"), parse_constant=_refuse_constant)
        except Exception as exc:  # ValueError, RecursionError, UnicodeDecodeError, ...
            raise BadRequest(f"not valid JSON ({type(exc).__name__})") from None
        if not isinstance(obj, dict):
            raise BadRequest("request must be a JSON object", obj)
        cmd = obj.get("cmd")
        if not isinstance(cmd, str):
            raise BadRequest("cmd must be a string", obj)
        if cmd not in COMMANDS:
            raise BadRequest("unknown cmd", obj)
        if cmd == "estop":  # never refused: a bad id is dropped (the reply's id is null), reason is not checked
            if not (isinstance(obj.get("id"), str) and REQ_ID_RE.fullmatch(obj["id"])):
                obj.pop("id", None)
            return obj
        _check_fields(obj, cmd)
        return obj
    except BadRequest:
        raise
    except Exception as exc:  # defensive: parsing never raises anything else
        raise BadRequest(f"unreadable request ({type(exc).__name__})", obj if isinstance(obj, dict) else None) from None


def make_reply(obj: Any, result: str, reason: str = "", **fields) -> dict:
    """The reply envelope for request ``obj`` (the decoded request, or None)."""
    req_id = None
    cmd = None
    if isinstance(obj, dict):
        rid = obj.get("id")
        if isinstance(rid, str) and REQ_ID_RE.fullmatch(rid):
            req_id = rid
        if isinstance(obj.get("cmd"), str):
            cmd = obj["cmd"][:32]
            try:
                cmd.encode("utf-8")
            except UnicodeEncodeError:  # a lone surrogate cannot be sent back
                cmd = None
    reply = {"v": WIRE_MAJOR, "id": req_id, "cmd": cmd, "result": result, "reason": reason, "ok": result == "ok"}
    reply.update(fields)
    return reply
