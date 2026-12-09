"""arm-exec/2 conformance: the step ids in the Design order, their time limits and the pure helpers (no sockets, no
dora).

``suite.py`` drives a running ``arm_command`` in managed mode as a gateway would and calls these on what it gets;
docs/CONFORMANCE.md lists what each step proves. Every time, window and budget below is the suite's own synthetic
choice for the reference arm, not a recommendation for a gateway; the two TTLs of the config come from the command
line and have no default (they are the operator's safety values).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from dora_moveit.arm_exec import PROTOCOL
from dora_moveit.arm_exec.codec import Schema, WireError, parse_strict
from dora_moveit.conformance.arm_api.checks import REACH_TOL, STILL_EPS, distance, joint_ranges, still  # noqa: F401
from dora_moveit.conformance.arm_l1.scenarios import far_point
from dora_moveit.description.arm import Chain

# (step, id): the Design's steps 1 to 12, with Ruling B20's two hard-deadline steps right after the lease lapse and
# the settle stop step right after the retire (7a)
STEPS: Tuple[Tuple[str, str], ...] = (
    ("1", "arm_exec.describe"),
    ("2", "arm_exec.revoke_evidence"),
    ("3", "arm_exec.rearm_health"),
    ("4", "arm_exec.plan_only"),
    ("5", "arm_exec.move_measured"),
    ("6", "arm_exec.gripper"),
    ("7", "arm_exec.retire"),
    ("7a", "arm_exec.settle_after_success"),
    ("8", "arm_exec.cancel"),
    ("9", "arm_exec.lease_lapse"),
    ("9a", "arm_exec.deadline_budget"),
    ("9b", "arm_exec.deadline_past"),
    ("10", "arm_exec.health_lapse"),
    ("11", "arm_exec.operator_motion"),
    ("12", "arm_exec.operator_estop"),
)
STEP_IDS: Tuple[str, ...] = tuple(i for _, i in STEPS)
GRIPPER_STEP = "arm_exec.gripper"

REPLY_TIMEOUT_S = 1.0        # a reply must arrive within this
KEEPER_REPLY_S = 3.0         # a keep-alive (pulse, renewal) without a reply this long is a fault
BOOT_BUDGET_S = 120.0        # from `dora run` until describe answers ready
WARM_UP_TIMEOUT_S = 5.0      # the reply timeout of the untimed warm-up on the operator port (not a limit)
MOTION_BUDGET_S = 30.0       # a motion has ended within this; also the budget_ns of the motions that must finish
EVIDENCE_WITHIN_S = 10.0     # after a revoke: evidence positive within this
EVIDENCE_WINDOW_NS = 200_000_000  # the window_ns the suite asks for (a gateway's choice; synthetic)
POLL_S = 0.05                # lookup, describe and state are asked this often while waiting
EXECUTING_LEAD_S = 0.3       # a motion has been executing this long when it is cancelled or estopped
WATCH_S = 1.5                # how long an ended motion is watched (record unchanged, arm still)
STILL_TAIL_S = 0.5           # the arm is still over the last this many seconds of the watch
LAPSE_SLACK_S = 1.0          # a lapsed lease, deadline or health has ended the motion or latched within this
ESTOP_WITHIN_S = 1.0         # after the operator's estop: the record CANCELED estop and the domain latched
RELEASE_WITHIN_S = 3.0       # after the operator's release: the gate no longer latched
SETTLE_S = 0.2               # after the gate is seen unlatched, a few 50 ms ticks so arm-exec/2 sees it too
HEALTH_PERIOD = 0.2          # a pulse every this fraction of the health TTL
RENEW_PERIOD = 0.25          # a renewal every this fraction of the lease TTL
MIN_TTL_NS = 200_000_000     # below this the keep-alive cannot be held over a 50 ms tick (a suite limit, no default)
LEASE_LAPSE_S = 0.4          # step 9: the lease the suite does not renew (at most the configured maximum)
BUDGET_FRACTION = 1.0 / 3.0  # step 9a: budget_ns is this fraction of the planned duration of the move
MIN_BUDGET_NS = 100_000_000
MIN_LEASE_NS = 150_000_000   # step 9a: the renewed lease is half the budget, at least this
PAST_NS = 1_000_000          # step 9b: valid_until is this far in the past
REARM_D_NS = (1_000_000_000, 1_500_000_000, 2_000_000_000)  # D_adapter, D_relay, D_provider after now
PLAN_END_TOL_RAD = 1e-3      # a plan ends this close to its target
MAX_PENDING = 16             # the config the suite writes (capacity values, not safety values)
MAX_MOTIONS = 32
ESTOP_REASON = "conformance"

VALUE_KIND = {"describe": "Describe", "health": "EmptyParams", "dispatch": "MotionRecord", "lookup": "MotionRecord",
              "renew": "EmptyParams", "cancel": "MotionRecord", "retire": "FenceAck", "revoke": "FenceAck",
              "evidence": "StopEnvelope", "rearm": "RearmResult", "state": "StateValue"}
FENCE_KIND = {"retire": "FenceAckRetire", "revoke": "FenceAckRevoke"}
GENERIC = {"v": PROTOCOL, "id": "invalid", "ok": False, "value": None, "error": {"code": "BAD_REQUEST"}}
_ID_UNSAFE = re.compile(r"[^A-Za-z0-9_.:-]")


class ReplyError(Exception):
    """A reply that is not strict JSON, not an ``ArmReply``, whose value is not its op's kind, or with another id."""


def check_reply(schema: Schema, op: str, data: bytes, request_id: str, generic: bool = False) -> dict:
    """The reply ``data`` to request ``request_id`` of ``op``, checked against the packaged schema: ``ArmReply``,
    then (``ok``) the op's value kind and, for a fence, the variant (``FenceAckRevoke``/``FenceAckRetire``).
    ``generic``: the generic ``BAD_REQUEST`` reply is expected (and nothing else). ``ReplyError`` says why not."""
    try:
        reply = parse_strict(data)
    except (WireError, ValueError) as exc:
        raise ReplyError(f"{op}: the reply is not strict JSON: {exc}") from None
    try:
        schema.validate("ArmReply", reply)
    except WireError as exc:
        raise ReplyError(f"{op}: the reply is not an ArmReply: {exc}") from None
    if reply == GENERIC:
        if generic:
            return reply
        raise ReplyError(f"{op}: the generic BAD_REQUEST reply (the request was refused at or before its decoder)")
    if generic:
        raise ReplyError(f"{op}: expected the generic BAD_REQUEST reply, got {brief(reply)}")
    if reply["id"] != request_id:
        raise ReplyError(f"{op}: the reply id {reply['id']!r} is not the request's {request_id!r}")
    if reply["ok"]:
        kinds = (VALUE_KIND[op],) + ((FENCE_KIND[op],) if op in FENCE_KIND else ())
        for kind in kinds:
            try:
                schema.validate(kind, reply["value"])
            except WireError as exc:
                raise ReplyError(f"{op}: the value is not a {kind}: {exc}") from None
    return reply


def brief(reply: dict) -> str:
    """A reply in a few words: ``ok`` or the error code and detail."""
    if reply.get("ok"):
        return "ok"
    error = reply.get("error") or {}
    detail = error.get("detail")
    if error.get("code") == "FENCE_SUPERSEDED":
        detail = f"current {((error.get('superseded') or {}).get('current_operation_id'))}"
    return f"{error.get('code')} {detail or ''}".rstrip()


def robot_id_for(arm: str) -> str:
    """The synthetic ``robot_id`` of the suite's config: ``conformance.<arm>`` as an identifier."""
    return f"conformance.{_ID_UNSAFE.sub('_', arm)}"[:128]


def exec_config(port: int, token: str, arm: str, resources: Sequence[str], health_ttl_ns: int,
                lease_ttl_ns: int) -> Dict[str, Any]:
    """The ``ARM_EXEC_CONFIG`` the suite writes: every key, the two TTLs as given (no default exists)."""
    return {"protocol": PROTOCOL, "port": int(port), "token": token, "robot_id": robot_id_for(arm),
            "resources": list(resources), "simulated": True, "max_pending": MAX_PENDING, "max_motions": MAX_MOTIONS,
            "health_max_ttl_ns": str(int(health_ttl_ns)), "lease_max_ttl_ns": str(int(lease_ttl_ns))}


# ------------------------------------------------------------------ motions (robot-exec/2 Motion)

def _common(plan_only: bool, budget_ns: int, valid_until: Optional[dict]) -> dict:
    out = {"plan_only": bool(plan_only), "budget_ns": str(int(budget_ns))}
    if valid_until is not None:
        out["valid_until"] = valid_until
    return out


def named_motion(name: str, plan_only: bool, budget_ns: int, valid_until: Optional[dict] = None) -> dict:
    return {"kind": "arm_named", "name": name, **_common(plan_only, budget_ns, valid_until)}


def joints_motion(names: Sequence[str], positions: Sequence[float], plan_only: bool, budget_ns: int,
                  valid_until: Optional[dict] = None) -> dict:
    return {"kind": "arm_joints", "positions": {n: float(v) for n, v in zip(names, positions)},
            **_common(plan_only, budget_ns, valid_until)}


def gripper_motion(position: float, plan_only: bool, budget_ns: int) -> dict:
    return {"kind": "gripper", "position": float(position), "effort": None, **_common(plan_only, budget_ns, None)}


def far_joints(current: Sequence[float], chain: Chain) -> List[float]:
    """A target for a motion the suite interrupts: L2.stop's far point (each joint toward the 25 % or 75 % point of its
    range, whichever is farther, at most 1.0 rad), so the move lasts long enough to be cut."""
    lower = [j.lower for j in chain.joints]
    upper = [j.upper for j in chain.joints]
    return [float(v) for v in far_point(current, lower, upper)]


def far_pose(current: Sequence[float], chain: Chain) -> Optional[Tuple[str, List[float]]]:
    """The named pose farthest from ``current`` (max-abs joint distance; the first on a tie), or None when the chain
    names none. On the reference arm at its start pose (``home``) it is ``ready`` (Ruling B7)."""
    best: Optional[Tuple[float, str]] = None
    for name, pose in chain.named_poses.items():
        d = distance(pose, current)
        if best is None or d > best[0]:
            best = (d, name)
    if best is None:
        return None
    return best[1], [float(v) for v in chain.named_poses[best[1]]]


def max_abs_diff(a: Dict[str, float], b: Dict[str, float]) -> float:
    """The largest ``|a[k] - b[k]|`` over the keys of ``b`` (a missing key counts as infinite)."""
    return max((abs(float(a[k]) - float(v)) if k in a else float("inf")) for k, v in b.items()) if b else 0.0
