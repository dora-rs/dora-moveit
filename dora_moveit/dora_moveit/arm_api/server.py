"""The arm_command core: answers one arm_api request at a time and advances active motions (docs/ARM_API.md).

Pure and non-blocking: ``handle`` answers one datagram, ``step`` advances the active motions once per tick and
``status_snapshot`` builds the ``status`` payload. MoveGroup is reached only through the ``Driver`` protocol (its
non-blocking surface), so tests drive the core with a fake. Sockets and the dora loop live in the node.

Every motion is planned first (``execute=False``), checked, and only then sent with ``execute(trajectory,
wait=False)``. A record becomes final only through ``MotionRecord.finish``, which refuses a second ending, so a
result arriving after a ``stop``, an ``estop`` or an observed gate latch never changes the record and the core
never executes a plan for it.
"""

import copy
import math
import re
import time
import traceback
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from dora_moveit.arm_api import (
    APP_PORT_ENV,
    ARRIVAL_TOLERANCE_ENV,
    DEFAULT_APP_PORT,
    DEFAULT_MOTION_TIMEOUT_S,
    DEFAULT_OPERATOR_PORT,
    END_EFFECTOR_ENV,
    MANAGED_REASON,
    MAX_RELATIVE_STEP_M,
    MOTION_TIMEOUT_ENV,
    OPERATOR_PORT_ENV,
    STALE_S,
    WORKSPACE_ENV,
)
from dora_moveit.arm_api.capabilities import build_capabilities, commandable_chain
from dora_moveit.arm_api.motions import MotionBook, MotionRecord
from dora_moveit.arm_api.plans import Box, chain_limits, parse_workspace, path_inside, plan_summary
from dora_moveit.arm_api.wire import (
    COMMANDS,
    GATED_CMDS,
    GRIPPER_CMDS,
    MOTION_CMDS,
    BadRequest,
    make_reply,
    parse_request,
)
from dora_moveit.arm_exec import ARM_EXEC_CONFIG_ENV
from dora_moveit.controller.messages import DEFAULTS, EE_KINDS
from dora_moveit.description.arm import ArmDescription

POSE_REACH_TOL_M = 0.01  # a move_pose plan must end with the tool point this close to the requested position
ESTOP_DEFAULT_REASON = "arm_api"
ESTOP_REASON_MAX = 64
NOTED_INPUTS = ("arm_joint_state", "gate_status")
_PORT_RE = re.compile(r"[0-9]{1,5}")


# ------------------------------------------------------------------ configuration

def _port(env: Mapping[str, str], name: str, default: int, allow_off: bool = False) -> Optional[int]:
    text = (env.get(name) or "").strip()
    if not text:
        return default
    if allow_off and text.lower() == "off":
        return None
    if _PORT_RE.fullmatch(text) is None or not 1 <= int(text) <= 65535:
        hint = ", or off" if allow_off else ""
        raise ValueError(f"{name}={text!r}: expected a port number 1..65535{hint}")
    return int(text)


@dataclass(frozen=True)
class ArmCommandConfig:
    operator_port: int = DEFAULT_OPERATOR_PORT
    app_port: Optional[int] = DEFAULT_APP_PORT  # None: the app port is off
    workspace: Optional[Box] = None
    motion_timeout_s: float = DEFAULT_MOTION_TIMEOUT_S
    end_effector: Optional[str] = None
    managed: bool = False  # ARM_EXEC_CONFIG is set: the operator port refuses motion verbs (arm-exec/2)
    arrival_tolerance: float = DEFAULTS.arrival_tolerance  # rad; the executor's, written into the app's env

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "ArmCommandConfig":
        """The configuration from the app's variables; a ValueError names the variable that is wrong."""
        operator_port = _port(env, OPERATOR_PORT_ENV, DEFAULT_OPERATOR_PORT)
        app_port = _port(env, APP_PORT_ENV, DEFAULT_APP_PORT, allow_off=True)
        if app_port == operator_port:
            raise ValueError(f"{OPERATOR_PORT_ENV} and {APP_PORT_ENV} are both {operator_port}: "
                             f"the two ports must differ")
        workspace = parse_workspace(env.get(WORKSPACE_ENV) or "")
        timeout_text = (env.get(MOTION_TIMEOUT_ENV) or "").strip()
        timeout = DEFAULT_MOTION_TIMEOUT_S
        if timeout_text:
            try:
                timeout = float(timeout_text)
            except ValueError:
                timeout = math.nan
            if not (math.isfinite(timeout) and timeout > 0):
                raise ValueError(f"{MOTION_TIMEOUT_ENV}={timeout_text!r}: expected a positive number of seconds")
        end_effector = (env.get(END_EFFECTOR_ENV) or "").strip() or None
        if end_effector is not None and end_effector not in EE_KINDS:
            raise ValueError(f"{END_EFFECTOR_ENV}={end_effector!r}: expected one of {EE_KINDS} or empty")
        arrival_text = (env.get(ARRIVAL_TOLERANCE_ENV) or "").strip()
        arrival = DEFAULTS.arrival_tolerance
        if arrival_text:
            try:
                arrival = float(arrival_text)
            except ValueError:
                arrival = math.nan
            if not (math.isfinite(arrival) and arrival > 0):
                raise ValueError(f"{ARRIVAL_TOLERANCE_ENV}={arrival_text!r}: expected a positive number of rad")
        managed = bool((env.get(ARM_EXEC_CONFIG_ENV) or "").strip())
        return cls(operator_port, app_port, workspace, timeout, end_effector, managed, arrival)


# ------------------------------------------------------------------ driver and state

class Driver(Protocol):
    """MoveGroup's non-blocking surface, as the core uses it."""

    last_error: str

    def begin_motion_async(self, joint_goal=None, execute: bool = True) -> None: ...
    def set_pose_target(self, pose) -> None: ...
    def plan_result(self): ...
    def plan_relative_path(self, dx, dy, dz, max_relative_step_m=0.10): ...
    def execute(self, trajectory, wait=True, timeout=30.0) -> bool: ...
    def execution_result(self) -> Optional[bool]: ...
    def stop(self, wait: bool = True, timeout: float = 3.0, id: Optional[str] = None) -> bool: ...
    def estop(self, reason: str) -> None: ...
    def release(self, timeout: float = 3.0, wait: bool = True) -> bool: ...
    def send_gripper(self, position: float, effort: Optional[float] = None) -> Optional[str]: ...
    def gripper_result(self, rid: str) -> Optional[str]: ...
    def gripper_state(self) -> Optional[dict]: ...
    def gate_status(self) -> Optional[dict]: ...
    def get_current_joint_values(self) -> List[float]: ...
    def handle_event(self, event) -> None: ...


def _default_fk() -> Callable:
    from dora_moveit.config import load_config
    from dora_moveit.ik_solver.advanced_ik_solver import ForwardKinematics

    return ForwardKinematics(config=load_config()).compute_fk


class ArmCommandState:
    """Everything the core keeps between requests: config, driver, motion records, receive times."""

    def __init__(self, config: ArmCommandConfig, driver: Driver, description: ArmDescription, group: str = "arm",
                 fk: Optional[Callable] = None, wall: Callable[[], float] = time.time,
                 instance_id: Optional[str] = None):
        self.config = config
        self.driver = driver
        self.description = description
        self.chain = commandable_chain(description, group)
        self.book = MotionBook()
        self.instance_id = instance_id if instance_id is not None else str(uuid.uuid4())
        self.capabilities = build_capabilities(
            description, self.chain.name, config.end_effector, config.workspace, config.motion_timeout_s,
            config.operator_port, config.app_port, self.instance_id, managed=config.managed,
            arrival_tolerance=config.arrival_tolerance)
        self.arrival_tolerance = config.arrival_tolerance
        self.exec_config = None  # the arm-exec/2 ArmExecConfig in managed mode (set by the node)
        self.exec_server = None  # the arm-exec/2 ArmExecServer in managed mode (built by the node, before any request)
        self.stamps: Dict[str, float] = {}  # input id -> receive time (the caller's monotonic clock)
        self.wall = wall
        self.fk = fk if fk is not None else _default_fk()
        self.v_max, self.a_max = chain_limits(self.chain)


def note_input(state: ArmCommandState, input_id: str, now: float) -> None:
    """Record when ``arm_joint_state`` or ``gate_status`` arrived (status ages and gate freshness use it)."""
    if input_id in NOTED_INPUTS:
        state.stamps[input_id] = now


def _age(state: ArmCommandState, input_id: str, now: float) -> Optional[float]:
    stamp = state.stamps.get(input_id)
    return None if stamp is None else now - stamp


def _fresh(age: Optional[float]) -> bool:
    return age is not None and 0.0 <= age <= STALE_S


def _fresh_gate(state: ArmCommandState, now: float) -> Optional[dict]:
    """The latest gate_status when it arrived within the last 2.0 s, else None."""
    if not _fresh(_age(state, "gate_status", now)):
        return None
    gate = state.driver.gate_status()
    return gate if isinstance(gate, dict) else None


def _log(what: str, exc: BaseException) -> None:
    """Print an error and its traceback. Never raises: the message is printed ASCII-escaped, and a message or a
    traceback that cannot be printed at all is left out."""
    try:
        line = f"[arm_command] {what}: {type(exc).__name__}: {exc}"
        print(line.encode("ascii", "backslashreplace").decode("ascii"))
        traceback.print_exc()
    except Exception:  # noqa: BLE001 - logging must not break handle's or step's promise never to raise
        pass


def _estop_reason(raw) -> str:
    """The reason forwarded with an estop: at most 64 characters of printable ASCII (anything else becomes ``?``),
    ``"arm_api"`` when it is missing, empty or not a string. It travels on to the gate, the executor and the adapter
    and into their logs."""
    if not isinstance(raw, str) or not raw:
        return ESTOP_DEFAULT_REASON
    return "".join(c if " " <= c <= "~" else "?" for c in raw[:ESTOP_REASON_MAX])


# ------------------------------------------------------------------ plans

def _trajectory(raw, num_joints: int) -> Optional[List[List[float]]]:
    """``raw`` as a list of joint lists, or None when it is empty, ragged, the wrong width or not finite."""
    try:
        q = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        return None
    if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] != num_joints or not np.all(np.isfinite(q)):
        return None
    return q.tolist()


def _ends_at(state: ArmCommandState, joints: Sequence[float], target) -> bool:
    position = np.asarray(state.fk(np.asarray(joints, dtype=float))[0], dtype=float)
    return float(np.linalg.norm(position - np.asarray(target, dtype=float))) <= POSE_REACH_TOL_M


def _abort_reason(reason: str) -> str:
    """A planning failure as an ABORTED reason: the IK node's ``ik_*`` and ``joint_jump`` pass, else plan_failed."""
    return reason if isinstance(reason, str) and (reason.startswith("ik_") or reason == "joint_jump") \
        else "plan_failed"


def _after_plan(state: ArmCommandState, rec: MotionRecord, raw_trajectory) -> None:
    """A plan arrived for ``rec``: summarise and check it, then end the motion or send the trajectory (never while
    the gate status reads latched)."""
    trajectory = _trajectory(raw_trajectory, len(state.chain.joints))
    if trajectory is None:
        rec.finish("ABORTED", "plan_failed")
        return
    rec.plan = plan_summary(trajectory, state.v_max, state.a_max)
    if rec.cmd == "move_pose" and not _ends_at(state, trajectory[-1], rec.handle):
        rec.finish("ABORTED", "plan_failed")  # an answer that does not reach the asked position is not this plan
        return
    box = state.config.workspace
    if box is not None and not path_inside(state.fk, trajectory, box):
        rec.finish("ABORTED", "workspace")
        return
    if rec.plan_only or len(trajectory) < 2:  # plan only, or already there: nothing to run
        rec.finish("SUCCEEDED")
        return
    gate = state.driver.gate_status()
    if isinstance(gate, dict) and gate.get("latched") is True:  # the gate status just read is latched: never run
        rec.finish("CANCELED", "estop")
        return
    sent = state.driver.execute(trajectory, wait=False)
    rec.phase = "executing"
    rec.executed = True
    if not sent:
        rec.finish("ABORTED", "execution_failed")


# ------------------------------------------------------------------ handle

def _refused(req: dict, reason: str) -> dict:
    return make_reply(req, "refused", reason)


def _chain_refusal(state: ArmCommandState, req: dict) -> Optional[str]:
    chain = req.get("chain")
    if chain is None or chain == state.chain.name:
        return None
    return "multi_chain" if chain in [c.name for c in state.description.chains] else "bad_params"


def _arm_motion(state: ArmCommandState, req: dict, motion_id: str, now: float) -> dict:
    cmd = req["cmd"]
    driver = state.driver
    chain = state.chain
    plan_only = req.get("plan_only") is True
    reason = _chain_refusal(state, req)
    if reason is not None:
        return _refused(req, reason)
    rec = MotionRecord(motion_id, cmd, "arm", now, plan_only=plan_only)

    if cmd in ("move_named", "move_joints"):
        if cmd == "move_named":
            if req["name"] not in chain.named_poses:
                return _refused(req, "unknown_name")
            goal = [float(v) for v in chain.named_poses[req["name"]]]
        elif req.get("positions") is not None:
            if len(req["positions"]) != len(chain.joints):
                return _refused(req, "bad_params")
            goal = [float(v) for v in req["positions"]]
        else:
            joints = req["joints"]
            if set(joints) != {j.name for j in chain.joints}:
                return _refused(req, "bad_params")
            goal = [float(joints[j.name]) for j in chain.joints]
        if not all(j.lower <= v <= j.upper for j, v in zip(chain.joints, goal)):
            return _refused(req, "limits")
        driver.begin_motion_async(joint_goal=goal, execute=False)

    elif cmd == "move_pose":
        position = [float(v) for v in req["position"]]
        pose = position
        if req.get("orientation") is not None:
            quat = np.asarray(req["orientation"], dtype=float)  # wire order [x, y, z, w]
            norm = float(np.linalg.norm(quat))
            if not (math.isfinite(norm) and norm > 1e-9):
                return _refused(req, "bad_params")
            x, y, z, w = (quat / norm).tolist()
            pose = position + [w, x, y, z]  # MoveGroup's order [x, y, z, qw, qx, qy, qz]
        driver.set_pose_target(pose)
        driver.begin_motion_async(execute=False)
        rec.handle = list(position)  # the end check of the plan compares against it

    else:  # move_relative: planned here, inside the request
        delta = [float(req.get(k) or 0.0) for k in ("dx", "dy", "dz")]
        if math.sqrt(sum(d * d for d in delta)) > MAX_RELATIVE_STEP_M:
            return _refused(req, "step_too_long")
        path = driver.plan_relative_path(*delta, max_relative_step_m=MAX_RELATIVE_STEP_M)
        if path.fraction < 1.0:
            rec.finish("ABORTED", _abort_reason(path.reason))
        else:
            _after_plan(state, rec, path.trajectory)

    state.book.add(rec)  # only once every driver call succeeded
    return make_reply(req, "ok", motion_id=motion_id)


def _gripper_target(req: dict):
    position = {"gripper_open": 1.0, "gripper_close": 0.0}.get(req["cmd"])
    if position is None:
        position = float(req["position"])
    return position, req.get("effort")


def gripper_refusal(state: ArmCommandState, req: dict) -> Optional[str]:
    """arm_api's parameter checks of a gripper verb: ``no_end_effector`` (none declared), ``bad_params`` (a
    ``position`` or ``effort`` outside [0, 1]), or None when they pass."""
    if state.config.end_effector is None:
        return "no_end_effector"
    position, effort = _gripper_target(req)
    if not 0.0 <= position <= 1.0 or (effort is not None and not 0.0 <= effort <= 1.0):
        return "bad_params"
    return None


def _gripper_motion(state: ArmCommandState, req: dict, motion_id: str, now: float) -> dict:
    reason = gripper_refusal(state, req)
    if reason is not None:
        return _refused(req, reason)
    position, effort = _gripper_target(req)
    rid = state.driver.send_gripper(position, None if effort is None else float(effort))
    if rid is None:
        return _refused(req, state.driver.last_error or "refused")
    state.book.add(MotionRecord(motion_id, req["cmd"], "gripper", now, phase="executing", executed=True,
                                handle=rid))
    return make_reply(req, "ok", motion_id=motion_id)


def _settle_all(state: ArmCommandState, final_state: str, reason: str) -> None:
    for rec in state.book.active_records():
        rec.finish(final_state, reason)


def _dispatch(req: dict, port_kind: str, state: ArmCommandState, now: float) -> dict:
    cmd = req["cmd"]
    driver = state.driver
    if port_kind not in COMMANDS[cmd].ports:
        return make_reply(req, "not_allowed", f"{cmd} is accepted on the operator port only")
    if state.config.managed and cmd in GATED_CMDS:
        return make_reply(req, "not_allowed", MANAGED_REASON)

    if cmd == "capabilities":
        return make_reply(req, "ok", capabilities=copy.deepcopy(state.capabilities))
    if cmd == "status":
        return make_reply(req, "ok", status=status_snapshot(state, now))
    if cmd == "motion":
        rec = state.book.get(req["motion_id"])
        if rec is None:
            return make_reply(req, "not_found", "no such motion in the history")
        return make_reply(req, "ok", motion=copy.deepcopy(rec.as_dict(now)))
    if cmd == "estop":
        driver.estop(_estop_reason(req.get("reason")))
        _settle_all(state, "CANCELED", "estop")
        return make_reply(req, "ok")
    if cmd == "stop":
        motion_id = req.get("motion_id")
        if motion_id is not None and motion_id not in [r.motion_id for r in state.book.active_records()]:
            return make_reply(req, "not_active", "no active motion has this motion_id")
        driver.stop(wait=False)
        _settle_all(state, "CANCELED", "user")
        return make_reply(req, "ok")

    if cmd == "release":
        gate = _fresh_gate(state, now)
        if gate is None:
            return make_reply(req, "gate_unknown", f"no gate_status in the last {STALE_S} s")
        if gate.get("mode") == "external":
            return _refused(req, "external_gate")
        driver.release(wait=False)
        return make_reply(req, "ok")
    return start_motion(state, req, now)  # every command left is a motion or gripper verb


def motion_gate(state: ArmCommandState, req: dict, now: float) -> Optional[dict]:
    """The gate checks of a motion or gripper verb, in arm_api's order: ``gate_unknown`` (no gate_status in the last
    2.0 s), ``estop_active`` (the gate is latched), ``busy`` (a motion of that resource is active); None when they
    pass."""
    gate = _fresh_gate(state, now)
    if gate is None:
        return make_reply(req, "gate_unknown", f"no gate_status in the last {STALE_S} s")
    if gate.get("latched") is True:
        return make_reply(req, "estop_active", str(gate.get("latch_reason") or "the gate is latched"))
    resource = "arm" if req["cmd"] in MOTION_CMDS else "gripper"
    active = state.book.active(resource)
    if active is not None:
        return make_reply(req, "busy", f"{resource} motion {active.motion_id} is active")
    return None


def start_motion(state: ArmCommandState, req: dict, now: float) -> dict:
    """Start one motion or gripper verb: the one path of the operator and app ports and of arm-exec/2. The gate
    checks (``motion_gate``), the motion id (``duplicate_motion_id`` when the history has it), then the motion. A
    record is added only once every driver call succeeded; a driver error propagates (the caller answers nothing)."""
    refusal = motion_gate(state, req, now)
    if refusal is not None:
        return refusal
    motion_id = req.get("motion_id") or req.get("id")
    if motion_id is None:
        motion_id = state.book.new_default_id(int(round(state.wall() * 1000)))
    elif state.book.get(motion_id) is not None:
        return _refused(req, "duplicate_motion_id")
    if req["cmd"] in GRIPPER_CMDS:
        return _gripper_motion(state, req, motion_id, now)
    return _arm_motion(state, req, motion_id, now)


def handle(raw: bytes, port_kind: str, state: ArmCommandState, now: float) -> Optional[dict]:
    """The reply to one request datagram received on ``port_kind`` ("app" or "operator").

    Never raises. None (send nothing: not delivered) only when a call into the driver raised; the error is printed.
    """
    try:
        req = parse_request(raw)
    except BadRequest as exc:
        return make_reply(exc.obj, "bad_request", exc.reason)
    try:
        return _dispatch(req, port_kind, state, now)
    except Exception as exc:
        _log(f"{req.get('cmd')} failed, no reply", exc)
        return None


# ------------------------------------------------------------------ step

def _advance(state: ArmCommandState, rec: MotionRecord) -> None:
    driver = state.driver
    if rec.resource == "gripper":
        result = driver.gripper_result(rec.handle)
        if result in ("reached", "blocked"):
            rec.finish("SUCCEEDED", result=result)
        elif result == "failed":
            rec.finish("ABORTED", "failed")
        elif result == "refused":
            why = (driver.last_error or "").rsplit(":", 1)[-1] or "unknown"
            rec.finish("ABORTED", f"refused:{why}")
        return
    if rec.phase == "planning":
        answer = driver.plan_result()
        if answer is None:
            return
        ok, trajectory, reason = answer
        if not ok:
            rec.finish("ABORTED", _abort_reason(reason))
            return
        _after_plan(state, rec, trajectory)
    elif rec.phase == "executing":
        result = driver.execution_result()
        if result is True:
            rec.finish("SUCCEEDED")
        elif result is False:
            rec.finish("ABORTED", "execution_failed")


def step(state: ArmCommandState, now: float) -> None:
    """Advance the active motions once. Never raises.

    An observed gate latch settles every active motion first (CANCELED ``estop``), so a plan that arrives while
    the gate is latched is never executed. Then each active motion reads its outcome from the driver (a motion whose
    outcome cannot be read ends ABORTED, and when something was already sent to the arm a stop is sent too); then a
    motion older than ``motion_timeout_s`` stops the arm and every active motion ends ABORTED ``timeout``.
    """
    try:
        gate = _fresh_gate(state, now)
        if gate is not None and gate.get("latched") is True:
            _settle_all(state, "CANCELED", "estop")
    except Exception as exc:
        _log("reading gate_status", exc)
    for rec in state.book.active_records():
        try:
            _advance(state, rec)
        except Exception as exc:  # end it rather than fail again on every tick
            _log(f"motion {rec.motion_id}", exc)
            failed = "failed" if rec.resource == "gripper" else (
                "plan_failed" if rec.phase == "planning" else "execution_failed")
            rec.finish("ABORTED", failed)
            if rec.executed:  # something was sent to the arm: stop it, best effort
                try:
                    state.driver.stop(wait=False)
                except Exception as stop_exc:  # noqa: BLE001
                    _log(f"stop after motion {rec.motion_id} failed", stop_exc)
    try:
        if any(now - rec.created > state.config.motion_timeout_s for rec in state.book.active_records()):
            state.driver.stop(wait=False)  # one stop holds the arm and the gripper
            _settle_all(state, "ABORTED", "timeout")
    except Exception as exc:  # the stop was not sent: the motions stay active and the next tick tries again
        _log("motion timeout stop", exc)


# ------------------------------------------------------------------ status

def _round(age: Optional[float]) -> Optional[float]:
    return None if age is None else round(age, 3)


def status_snapshot(state: ArmCommandState, now: float) -> dict:
    """The ``status`` payload (docs/ARM_API.md, Status)."""
    driver = state.driver
    stale: List[str] = []

    joints_age = _age(state, "arm_joint_state", now)
    positions = position = orientation = None
    if joints_age is not None:
        positions = [float(v) for v in driver.get_current_joint_values()]
        try:
            pos, rot = state.fk(np.asarray(positions, dtype=float))
            position = [float(v) for v in np.asarray(pos, dtype=float)]
            orientation = [float(v) for v in Rotation.from_matrix(np.asarray(rot, dtype=float)).as_quat()]
        except Exception as exc:
            _log("forward kinematics for status", exc)
    if not _fresh(joints_age):
        stale.append("joints")
    if not _fresh(joints_age) or position is None:
        stale.append("tool_pose")

    gate_age = _age(state, "gate_status", now)
    gate = driver.gate_status() if gate_age is not None else None
    gate = gate if isinstance(gate, dict) else None

    gripper = None
    if state.config.end_effector is not None:
        report = driver.gripper_state() if gate is not None else None
        if isinstance(report, dict):
            gripper = {**copy.deepcopy(report), "age_s": _round(gate_age)}
        if gripper is None or not _fresh(gate_age):
            stale.append("gripper")

    gate_part: Dict[str, Any] = {"latched": None, "latch_reason": None, "age_s": None, "stop": None,
                                 "estop_state": None}
    if gate is not None:
        adapter = gate.get("adapter")
        adapter = adapter if isinstance(adapter, dict) else {}
        estop = adapter.get("estop")
        gate_part = {
            "latched": gate.get("latched"),
            "latch_reason": gate.get("latch_reason"),
            "age_s": _round(gate_age),
            "stop": copy.deepcopy(adapter.get("stop")),
            "estop_state": estop.get("state") if isinstance(estop, dict) else None,
        }
    if gate is None or not _fresh(gate_age):
        stale.append("gate")

    arm = state.book.latest("arm")
    grip = state.book.latest("gripper")
    return {
        "robot": state.description.name,
        "instance_id": state.instance_id,
        "time": round(float(state.wall()), 3),
        "stale": stale,
        "joints": {"names": [j.name for j in state.chain.joints], "positions": positions,
                   "age_s": _round(joints_age)},
        "tool_pose": {"position": position, "orientation": orientation, "frame": "base",
                      "age_s": _round(joints_age)},
        "gripper": gripper,
        "gate": gate_part,
        "motion": copy.deepcopy(arm.as_dict(now)) if arm is not None else None,
        "gripper_motion": copy.deepcopy(grip.as_dict(now)) if grip is not None else None,
    }
