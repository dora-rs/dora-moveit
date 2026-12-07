"""Messages of the arm controller contract 1.2 (docs/ARM_CONTROLLER_CONTRACT.md).

Every message is UTF-8 JSON in a uint8 Arrow array. Units: rad, rad/s, s. Joints are addressed by chain name
and joint name; a message whose names do not match the arm description is rejected whole, never matched by
position. Decoders raise ``ContractError`` on anything off-format; ``decode_estop`` never raises: a bad
emergency-stop message is still an emergency stop.

Contract 1.2 adds optional source stamps to ``arm_joint_state`` and ``arm_status`` (``SourceStamp``) and
``stop.stamp_mono_ns`` to a stamped ``arm_status``: all or nothing. A message without them encodes byte for byte
as in 1.1 (apart from ``contract``); the decoders stay strict, so a 1.1 core refuses a stamped message.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import pyarrow as pa

CONTRACT_VERSION = "1.2"

U64_MAX = 2**64 - 1
# ``source_instance`` and ``boot_id``: 1-128 characters of [A-Za-z0-9_.:-].
_IDENT = re.compile(r"[A-Za-z0-9_.:-]{1,128}")

MODES = ("setpoint", "trajectory")
TIMINGS = ("exact", "controller")
ESTOP_STATES = ("issued", "confirmed")
STOP_STATES = ("issued", "confirmed", "failed")
RELEASE_STATES = ("done", "refused")
EXECUTION_STATES = ("accepted", "running", "succeeded", "failed", "cancelled", "stopped")
EE_KINDS = ("gripper",)
EE_STATES = ("idle", "moving", "reached", "blocked", "failed")
# The ``arm_status`` fault of a gripper command the adapter refused: ``end_effector_refused:<reason>``.
EE_REFUSED_PREFIX = "end_effector_refused:"
EE_REFUSAL_REASONS = ("format", "not_finite", "out_of_range", "estop_latched")

MALFORMED_ESTOP = "malformed_estop"
DEFAULT_ESTOP_REASON = "estop"

# A setpoint's ``expires_in`` must lie in (0, SETPOINT_EXPIRY_MAX_S]: a longer lifetime would let the arm keep
# following a stale target after the commands stopped (contract item 4), so such a setpoint is refused.
SETPOINT_EXPIRY_MAX_S = 1.0

# Field paths of the contract's messages; the fingerprint is in dora_moveit/contracts/versions.yaml.
ARM_CONTROLLER_FIELDS: Tuple[str, ...] = (
    "joint_setpoint.seq",
    "joint_setpoint.expires_in",
    "joint_setpoint.chains",
    "joint_setpoint.chains.*.names",
    "joint_setpoint.chains.*.position",
    "joint_trajectory.id",
    "joint_trajectory.timing",
    "joint_trajectory.goal_tolerance",
    "joint_trajectory.goal_time_tolerance",
    "joint_trajectory.chains",
    "joint_trajectory.points[].t",
    "joint_trajectory.points[].chains",
    "stop.id",
    "estop.reason",
    "release.id",
    "arm_joint_state.stamp",
    "arm_joint_state.chains",
    "arm_joint_state.chains.*.names",
    "arm_joint_state.chains.*.position",
    "arm_joint_state.chains.*.velocity",
    "arm_joint_state.seq",
    "arm_joint_state.stamp_mono_ns",
    "arm_joint_state.source_instance",
    "arm_joint_state.boot_id",
    "arm_joint_state.stamp_uncertainty_ns",
    "arm_status.stamp",
    "arm_status.contract",
    "arm_status.mode",
    "arm_status.timing",
    "arm_status.enabled",
    "arm_status.estop",
    "arm_status.estop.reason",
    "arm_status.estop.state",
    "arm_status.stop",
    "arm_status.stop.id",
    "arm_status.stop.state",
    "arm_status.stop.stamp_mono_ns",
    "arm_status.seq",
    "arm_status.stamp_mono_ns",
    "arm_status.source_instance",
    "arm_status.boot_id",
    "arm_status.stamp_uncertainty_ns",
    "arm_status.release",
    "arm_status.release.id",
    "arm_status.release.state",
    "arm_status.execution",
    "arm_status.execution.id",
    "arm_status.execution.state",
    "arm_status.execution.reason",
    "arm_status.fault",
    "end_effector.id",
    "end_effector.position",
    "end_effector.effort",
    "arm_status.end_effector",
    "arm_status.end_effector.kind",
    "arm_status.end_effector.position",
    "arm_status.end_effector.target",
    "arm_status.end_effector.id",
    "arm_status.end_effector.state",
    "arm_status.end_effector.fault",
)


class ContractError(ValueError):
    """A message does not follow the contract; the text says which part."""


class _NonFinite(ContractError):
    """A NaN or Infinity token in a message."""


class EndEffectorRefused(ContractError):
    """A gripper command the adapter must refuse; ``reason`` is ``format``, ``not_finite`` or ``out_of_range``."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"end_effector: {detail}")
        self.reason = reason


@dataclass(frozen=True)
class ContractDefaults:
    setpoint_expiry_s: float = 0.1
    stop_velocity: float = 0.05
    still_window_s: float = 0.2
    still_position_eps: float = 0.002
    stop_confirm_timeout_s: float = 2.0
    arrival_tolerance: float = 0.02
    arrival_settle_s: float = 0.2
    arrival_timeout_s: float = 2.0
    state_min_rate_hz: float = 20.0
    status_max_interval_s: float = 0.2
    upstream_lost_s: float = 1.0
    start_limit_tolerance: float = 0.05
    ee_timeout_s: float = 5.0


DEFAULTS = ContractDefaults()


@dataclass(frozen=True)
class ChainState:
    names: Tuple[str, ...]
    position: Tuple[float, ...]
    velocity: Optional[Tuple[Optional[float], ...]]  # None: unknown; an element None: that joint unknown


@dataclass(frozen=True)
class SourceStamp:
    """Contract 1.2: where and when a message was measured. ``uncertainty_ns`` 0 is not sent (absent = 0)."""
    seq: int
    stamp_mono_ns: int
    source_instance: str
    boot_id: str
    uncertainty_ns: int = 0


@dataclass(frozen=True)
class JointState:
    stamp: float
    chains: Dict[str, ChainState]
    source: Optional[SourceStamp] = None


@dataclass(frozen=True)
class ChainTarget:
    names: Tuple[str, ...]
    position: Tuple[float, ...]


@dataclass(frozen=True)
class Setpoint:
    seq: int
    expires_in: float
    chains: Dict[str, ChainTarget]


@dataclass(frozen=True)
class TrajPoint:
    t: float
    chains: Dict[str, Tuple[float, ...]]


@dataclass(frozen=True)
class Trajectory:
    id: str
    timing: str
    goal_tolerance: float
    goal_time_tolerance: float
    chains: Dict[str, Tuple[str, ...]]
    points: Tuple[TrajPoint, ...]


@dataclass(frozen=True)
class Ack:
    id: str
    state: str
    stamp_mono_ns: Optional[int] = None  # only ``stop`` of a stamped status carries it


@dataclass(frozen=True)
class EstopState:
    reason: str
    state: str


@dataclass(frozen=True)
class ExecState:
    id: str
    state: str
    reason: str


@dataclass(frozen=True)
class EndEffectorCommand:
    id: str
    position: float  # 0 closed .. 1 fully open
    effort: Optional[float]  # 0..1 of the adapter's maximum grip; None: the adapter's default


@dataclass(frozen=True)
class EndEffectorState:
    kind: str
    position: float
    target: Optional[float]
    id: Optional[str]
    state: str
    fault: Optional[str]


@dataclass(frozen=True)
class ArmStatus:
    stamp: float
    contract: str
    mode: str
    timing: Optional[str]
    enabled: bool
    estop: Optional[EstopState]
    stop: Optional[Ack]
    release: Optional[Ack]
    execution: Optional[ExecState]
    fault: Optional[str]
    end_effector: Optional[EndEffectorState] = None
    source: Optional[SourceStamp] = None


Message = Union[JointState, Setpoint, Trajectory, ArmStatus, EndEffectorCommand]


# ---------------------------------------------------------------- encoding

def _bytes_array(obj: Any) -> pa.Array:
    text = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    return pa.array(list(text.encode("utf-8")), type=pa.uint8())


def _opt(value, fn):
    return None if value is None else fn(value)


def _source_body(source: Optional[SourceStamp]) -> dict:
    if source is None:
        return {}
    body = {"seq": source.seq, "stamp_mono_ns": source.stamp_mono_ns,
            "source_instance": source.source_instance, "boot_id": source.boot_id}
    if source.uncertainty_ns:
        body["stamp_uncertainty_ns"] = source.uncertainty_ns
    return body


def _stop_body(a: Ack) -> dict:
    body = {"id": a.id, "state": a.state}
    if a.stamp_mono_ns is not None:
        body["stamp_mono_ns"] = a.stamp_mono_ns
    return body


def encode(msg: Message) -> pa.Array:
    """A contract message as a uint8 Arrow array of UTF-8 JSON."""
    if isinstance(msg, JointState):
        return _bytes_array({"stamp": msg.stamp, "chains": {
            name: {"names": list(c.names), "position": list(c.position),
                   "velocity": None if c.velocity is None else list(c.velocity)}
            for name, c in msg.chains.items()}, **_source_body(msg.source)})
    if isinstance(msg, Setpoint):
        return _bytes_array({"seq": msg.seq, "expires_in": msg.expires_in, "chains": {
            name: {"names": list(c.names), "position": list(c.position)} for name, c in msg.chains.items()}})
    if isinstance(msg, Trajectory):
        return _bytes_array({
            "id": msg.id, "timing": msg.timing, "goal_tolerance": msg.goal_tolerance,
            "goal_time_tolerance": msg.goal_time_tolerance,
            "chains": {name: list(names) for name, names in msg.chains.items()},
            "points": [{"t": p.t, "chains": {n: list(v) for n, v in p.chains.items()}} for p in msg.points]})
    if isinstance(msg, EndEffectorCommand):
        return _bytes_array({"id": msg.id, "position": msg.position, "effort": msg.effort})
    if isinstance(msg, ArmStatus):
        body = {
            "stamp": msg.stamp, "contract": msg.contract, "mode": msg.mode, "timing": msg.timing,
            "enabled": msg.enabled,
            "estop": _opt(msg.estop, lambda e: {"reason": e.reason, "state": e.state}),
            "stop": _opt(msg.stop, _stop_body),
            "release": _opt(msg.release, lambda a: {"id": a.id, "state": a.state}),
            "execution": _opt(msg.execution, lambda x: {"id": x.id, "state": x.state, "reason": x.reason}),
            "fault": msg.fault}
        body.update(_source_body(msg.source))
        if msg.end_effector is not None:
            e = msg.end_effector
            body["end_effector"] = {"kind": e.kind, "position": e.position, "target": e.target, "id": e.id,
                                    "state": e.state, "fault": e.fault}
        return _bytes_array(body)
    raise TypeError(f"cannot encode {type(msg).__name__}")


def encode_request(id: str) -> pa.Array:
    """``stop`` and ``release``: ``{"id": ...}``."""
    return _bytes_array({"id": id})


def encode_estop(reason: str = DEFAULT_ESTOP_REASON) -> pa.Array:
    return _bytes_array({"reason": reason})


# ---------------------------------------------------------------- decoding

def _parse_constant(token: str):
    raise _NonFinite(f"non-finite number {token} in message")


def _loads(value, what: str, parse_constant: Callable[[str], Any] = _parse_constant) -> Any:
    if value is None:
        raise ContractError(f"{what}: no data")
    try:
        if isinstance(value, (bytes, bytearray)):
            raw = bytes(value)
        else:
            raw = bytes(value.to_pylist()) if isinstance(value, (pa.Array, pa.ChunkedArray)) else bytes(value)
        return json.loads(raw.decode("utf-8"), parse_constant=parse_constant)
    except ContractError:
        raise
    except (ValueError, TypeError, AttributeError, pa.ArrowException) as exc:
        raise ContractError(f"{what}: not UTF-8 JSON in a uint8 array ({exc})") from exc


def _obj(value: Any, path: str, required: Tuple[str, ...], optional: Tuple[str, ...] = ()) -> dict:
    if not isinstance(value, dict):
        raise ContractError(f"{path}: expected an object")
    for key in value:
        if key not in required and key not in optional:
            raise ContractError(f"{path}.{key}: unknown key")
    for key in required:
        if key not in value:
            raise ContractError(f"{path}.{key}: missing")
    return value


def _num(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{path}: expected a number")
    try:
        f = float(value)
    except OverflowError:  # an integer literal too large for a float
        raise ContractError(f"{path}: not a finite number (integer out of range)") from None
    if not math.isfinite(f):
        raise ContractError(f"{path}: not a finite number")
    return f


def valid_expires_in(value: float) -> bool:
    """A setpoint lifetime the contract accepts: finite, > 0 and at most ``SETPOINT_EXPIRY_MAX_S``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        v = float(value)
    except OverflowError:
        return False
    return math.isfinite(v) and 0.0 < v <= SETPOINT_EXPIRY_MAX_S


def _int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{path}: expected an integer")
    return value


def _str(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ContractError(f"{path}: expected a string")
    return value


def _enum(value: Any, path: str, allowed: Tuple[str, ...]) -> str:
    if value not in allowed:
        raise ContractError(f"{path}: {value!r} is not one of {list(allowed)}")
    return value


def _list(value: Any, path: str) -> list:
    if not isinstance(value, list):
        raise ContractError(f"{path}: expected an array")
    return value


def _names(value: Any, path: str) -> Tuple[str, ...]:
    names = tuple(_str(n, f"{path}[{i}]") for i, n in enumerate(_list(value, path)))
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise ContractError(f"{path}: duplicate joint names {dup}")
    return names


def _numbers(value: Any, path: str, count: int, chain: str) -> Tuple[float, ...]:
    vals = tuple(_num(v, f"{path}[{i}]") for i, v in enumerate(_list(value, path)))
    if len(vals) != count:
        raise ContractError(f"chain {chain!r}: {path} has {len(vals)} values for {count} joint names")
    return vals


def _chains(value: Any, path: str) -> dict:
    if not isinstance(value, dict):
        raise ContractError(f"{path}: expected an object keyed by chain name")
    return value


def _u64(value: Any, path: str, minimum: int = 0) -> int:
    if type(value) is not int:
        raise ContractError(f"{path}: expected an integer")
    if not minimum <= value <= U64_MAX:
        raise ContractError(f"{path}: {value} is outside [{minimum}, {U64_MAX}]")
    return value


def _ident(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _IDENT.fullmatch(value):
        raise ContractError(f"{path}: expected 1-128 characters of [A-Za-z0-9_.:-]")
    return value


_SOURCE_KEYS = ("seq", "stamp_mono_ns", "source_instance", "boot_id")
_SOURCE_OPTIONAL = "stamp_uncertainty_ns"


def _source(d: dict, path: str) -> Optional[SourceStamp]:
    """The source stamp group of a message object (already checked for unknown keys): all four keys or none."""
    present = [k for k in _SOURCE_KEYS if k in d]
    if not present:
        if _SOURCE_OPTIONAL in d:
            raise ContractError(f"{path}.{_SOURCE_OPTIONAL}: without {', '.join(_SOURCE_KEYS)}")
        return None
    missing = [k for k in _SOURCE_KEYS if k not in d]
    if missing:
        raise ContractError(f"{path}.{missing[0]}: missing (the source stamp is all or nothing: "
                            f"{', '.join(_SOURCE_KEYS)})")
    return SourceStamp(
        seq=_u64(d["seq"], f"{path}.seq", 1),
        stamp_mono_ns=_u64(d["stamp_mono_ns"], f"{path}.stamp_mono_ns"),
        source_instance=_ident(d["source_instance"], f"{path}.source_instance"),
        boot_id=_ident(d["boot_id"], f"{path}.boot_id"),
        uncertainty_ns=_u64(d.get(_SOURCE_OPTIONAL, 0), f"{path}.{_SOURCE_OPTIONAL}"))


def decode_state(value) -> JointState:
    d = _obj(_loads(value, "arm_joint_state"), "arm_joint_state", ("stamp", "chains"),
             _SOURCE_KEYS + (_SOURCE_OPTIONAL,))
    source = _source(d, "arm_joint_state")
    chains = {}
    for cname, c in _chains(d["chains"], "arm_joint_state.chains").items():
        p = f"arm_joint_state.chains.{cname}"
        c = _obj(c, p, ("names", "position"), ("velocity",))
        names = _names(c["names"], f"{p}.names")
        position = _numbers(c["position"], f"{p}.position", len(names), cname)
        velocity = None
        if c.get("velocity") is not None:
            vel = _list(c["velocity"], f"{p}.velocity")
            if len(vel) != len(names):
                raise ContractError(f"chain {cname!r}: {p}.velocity has {len(vel)} values for {len(names)} joint names")
            velocity = tuple(None if v is None else _num(v, f"{p}.velocity[{i}]") for i, v in enumerate(vel))
        chains[cname] = ChainState(names, position, velocity)
    return JointState(_num(d["stamp"], "arm_joint_state.stamp"), chains, source)


def decode_setpoint(value) -> Setpoint:
    d = _obj(_loads(value, "joint_setpoint"), "joint_setpoint", ("seq", "expires_in", "chains"))
    chains = {}
    for cname, c in _chains(d["chains"], "joint_setpoint.chains").items():
        p = f"joint_setpoint.chains.{cname}"
        c = _obj(c, p, ("names", "position"))
        names = _names(c["names"], f"{p}.names")
        chains[cname] = ChainTarget(names, _numbers(c["position"], f"{p}.position", len(names), cname))
    expires_in = _num(d["expires_in"], "joint_setpoint.expires_in")
    if not valid_expires_in(expires_in):
        raise ContractError(f"joint_setpoint.expires_in: {expires_in} s is outside (0, {SETPOINT_EXPIRY_MAX_S}]")
    return Setpoint(_int(d["seq"], "joint_setpoint.seq"), expires_in, chains)


def decode_trajectory(value) -> Trajectory:
    p0 = "joint_trajectory"
    d = _obj(_loads(value, p0), p0,
             ("id", "timing", "goal_tolerance", "goal_time_tolerance", "chains", "points"))
    spec = {cname: _names(names, f"{p0}.chains.{cname}")
            for cname, names in _chains(d["chains"], f"{p0}.chains").items()}
    points, last_t = [], None
    for i, pt in enumerate(_list(d["points"], f"{p0}.points")):
        pp = f"{p0}.points[{i}]"
        pt = _obj(pt, pp, ("t", "chains"))
        t = _num(pt["t"], f"{pp}.t")
        if last_t is not None and t < last_t:
            raise ContractError(f"{p0}.points[{i}].t: {t} is earlier than the previous point ({last_t})")
        last_t = t
        pc = _chains(pt["chains"], f"{pp}.chains")
        if set(pc) != set(spec):
            raise ContractError(f"{pp}.chains: chains {sorted(pc)} differ from the trajectory's {sorted(spec)}")
        points.append(TrajPoint(t, {c: _numbers(pc[c], f"{pp}.chains.{c}", len(spec[c]), c) for c in spec}))
    return Trajectory(
        id=_str(d["id"], f"{p0}.id"),
        timing=_enum(d["timing"], f"{p0}.timing", TIMINGS),
        goal_tolerance=_num(d["goal_tolerance"], f"{p0}.goal_tolerance"),
        goal_time_tolerance=_num(d["goal_time_tolerance"], f"{p0}.goal_time_tolerance"),
        chains=spec, points=tuple(points))


def _ack(value: Any, path: str, states: Tuple[str, ...], stamped: bool = False) -> Optional[Ack]:
    """A ``stop`` or ``release`` object. ``stamped``: ``stamp_mono_ns`` is required (the stop of a stamped status);
    otherwise it is an unknown key (an unstamped status's stop, and ``release`` always)."""
    if value is None:
        return None
    v = _obj(value, path, ("id", "state") + (("stamp_mono_ns",) if stamped else ()))
    stamp = _u64(v["stamp_mono_ns"], f"{path}.stamp_mono_ns") if stamped else None
    return Ack(_str(v["id"], f"{path}.id"), _enum(v["state"], f"{path}.state", states), stamp)


def decode_status(value) -> ArmStatus:
    p = "arm_status"
    d = _obj(_loads(value, p), p, ("stamp", "contract", "mode", "timing", "enabled", "estop", "stop", "release",
                                   "execution", "fault"), ("end_effector",) + _SOURCE_KEYS + (_SOURCE_OPTIONAL,))
    source = _source(d, p)
    if not isinstance(d["enabled"], bool):
        raise ContractError(f"{p}.enabled: expected a boolean")
    timing = d["timing"]
    if timing is not None:
        _enum(timing, f"{p}.timing", TIMINGS)
    estop = None
    if d["estop"] is not None:
        e = _obj(d["estop"], f"{p}.estop", ("reason", "state"))
        estop = EstopState(_str(e["reason"], f"{p}.estop.reason"), _enum(e["state"], f"{p}.estop.state", ESTOP_STATES))
    execution = None
    if d["execution"] is not None:
        x = _obj(d["execution"], f"{p}.execution", ("id", "state", "reason"))
        execution = ExecState(_str(x["id"], f"{p}.execution.id"),
                              _enum(x["state"], f"{p}.execution.state", EXECUTION_STATES),
                              _str(x["reason"], f"{p}.execution.reason"))
    fault = None if d["fault"] is None else _str(d["fault"], f"{p}.fault")
    end_effector = None
    if d.get("end_effector") is not None:
        pe = f"{p}.end_effector"
        e = _obj(d["end_effector"], pe, ("kind", "position", "target", "id", "state", "fault"))
        end_effector = EndEffectorState(
            kind=_enum(e["kind"], f"{pe}.kind", EE_KINDS),
            position=_num(e["position"], f"{pe}.position"),
            target=None if e["target"] is None else _num(e["target"], f"{pe}.target"),
            id=None if e["id"] is None else _str(e["id"], f"{pe}.id"),
            state=_enum(e["state"], f"{pe}.state", EE_STATES),
            fault=None if e["fault"] is None else _str(e["fault"], f"{pe}.fault"))
    return ArmStatus(
        stamp=_num(d["stamp"], f"{p}.stamp"),
        contract=_str(d["contract"], f"{p}.contract"),
        mode=_enum(d["mode"], f"{p}.mode", MODES),
        timing=timing, enabled=d["enabled"], estop=estop,
        stop=_ack(d["stop"], f"{p}.stop", STOP_STATES, source is not None),
        release=_ack(d["release"], f"{p}.release", RELEASE_STATES),
        execution=execution, fault=fault, end_effector=end_effector, source=source)


def _ee_unit(value: Any, path: str) -> float:
    """A gripper number in [0, 1]; a non-number is ``format``, a NaN or infinity ``not_finite``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EndEffectorRefused("format", f"{path}: expected a number")
    try:
        f = float(value)
    except OverflowError:
        raise EndEffectorRefused("not_finite", f"{path}: integer out of range") from None
    if not math.isfinite(f):
        raise EndEffectorRefused("not_finite", f"{path}: not a finite number")
    if not 0.0 <= f <= 1.0:
        raise EndEffectorRefused("out_of_range", f"{path}: {f} is outside [0, 1]")
    return f


def decode_end_effector(value) -> EndEffectorCommand:
    """A gripper command; ``EndEffectorRefused`` (with its ``reason``) when the adapter must refuse it."""
    try:
        raw = _loads(value, "end_effector")
    except _NonFinite as exc:
        raise EndEffectorRefused("not_finite", str(exc)) from exc
    except ContractError as exc:
        raise EndEffectorRefused("format", str(exc)) from exc
    try:
        d = _obj(raw, "end_effector", ("id", "position", "effort"))
        id_ = _str(d["id"], "end_effector.id")
    except ContractError as exc:
        raise EndEffectorRefused("format", str(exc)) from exc
    position = _ee_unit(d["position"], "end_effector.position")
    effort = None if d["effort"] is None else _ee_unit(d["effort"], "end_effector.effort")
    return EndEffectorCommand(id_, position, effort)


def end_effector_id(value) -> Optional[str]:
    """The ``id`` of a gripper command when it is a JSON object with a string id; never raises. A NaN or an infinity
    elsewhere in the command does not hide its id (the refusal of a non-finite command reports it)."""
    try:
        d = _loads(value, "end_effector", parse_constant=float)
    except Exception:  # noqa: BLE001 - best effort
        return None
    if isinstance(d, dict) and isinstance(d.get("id"), str):
        return d["id"]
    return None


def decode_request(value) -> str:
    """The id of a ``stop`` or ``release`` message."""
    d = _obj(_loads(value, "request"), "request", ("id",))
    return _str(d["id"], "request.id")


def decode_estop(value) -> str:
    """The reason of an ``estop`` message. Never raises: anything unreadable is ``"malformed_estop"``."""
    try:
        d = _loads(value, "estop")
        if not isinstance(d, dict) or set(d) - {"reason"}:
            return MALFORMED_ESTOP
        if "reason" not in d:
            return DEFAULT_ESTOP_REASON
        if not isinstance(d["reason"], str):
            return MALFORMED_ESTOP
        return d["reason"] or DEFAULT_ESTOP_REASON
    except Exception:  # noqa: BLE001 - a bad estop message must still stop the arm
        return MALFORMED_ESTOP


# ---------------------------------------------------------------- names

def order_by_description(chains: Dict[str, Union[ChainState, ChainTarget]],
                         spec: Dict[str, Tuple[str, ...]]) -> Dict[str, np.ndarray]:
    """Positions per chain in the description's joint order, matched by name.

    A chain or joint that is missing, extra or unknown makes the whole message invalid (``ContractError``
    naming the chain and joints); nothing is matched by position.
    """
    extra = sorted(set(chains) - set(spec))
    if extra:
        raise ContractError(f"chains {extra} are not in the arm description (chains: {sorted(spec)})")
    missing = sorted(set(spec) - set(chains))
    if missing:
        raise ContractError(f"chains {missing} of the arm description are missing from the message")
    out = {}
    for cname, want in spec.items():
        c = chains[cname]
        by_name = dict(zip(c.names, c.position))
        unknown = [n for n in c.names if n not in want]
        absent = [n for n in want if n not in by_name]
        if unknown or absent:
            parts = []
            if absent:
                parts.append(f"missing joints {absent}")
            if unknown:
                parts.append(f"unknown joints {unknown}")
            raise ContractError(f"chain {cname!r}: {', '.join(parts)} (description: {list(want)})")
        out[cname] = np.array([by_name[n] for n in want], dtype=float)
    return out


def chain_spec(desc) -> Dict[str, Tuple[str, ...]]:
    """Chain name to joint names, in the description's order."""
    return {c.name: tuple(j.name for j in c.joints) for c in desc.chains}
