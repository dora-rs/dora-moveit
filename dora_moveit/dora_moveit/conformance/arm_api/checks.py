"""arm_api conformance: the check ids, their time limits and the pure judges (no sockets, no dora).

``suite.py`` drives a running ``arm_command`` app and calls these on its replies; docs/CONFORMANCE.md lists what
each id proves.
"""

from __future__ import annotations

import dataclasses
import math
import re
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from dora_moveit.arm_api import API_NAME, API_VERSION, MAX_RELATIVE_STEP_M
from dora_moveit.arm_api.capabilities import description_sha256
from dora_moveit.arm_api.wire import COMMANDS, GRIPPER_CMDS
from dora_moveit.conformance.arm_check.report import Check
from dora_moveit.conformance.arm_l1.scenarios import toward_middle
from dora_moveit.conformance.arm_l2.checks import NOISE_MARGIN
from dora_moveit.controller.messages import DEFAULTS
from dora_moveit.description.arm import ArmDescription, Chain

MOTION_IDS = ("arm_api.capabilities", "arm_api.status", "arm_api.plan_only", "arm_api.move_named",
              "arm_api.busy", "arm_api.stop_mid_move", "arm_api.stop_during_plan", "arm_api.estop_app_port",
              "arm_api.refused_while_latched", "arm_api.release_ports")
FAKE_IDS = ("arm_api.app_port_off", "arm_api.gripper", "arm_api.gripper_busy")
ARM_API_IDS = MOTION_IDS + FAKE_IDS

API_TIMEOUT_S = 1.0        # a reply must arrive within this
BOOT_BUDGET_S = 120.0      # from `dora run` until capabilities answers and status has fresh joints and gate
WARM_UP_TIMEOUT_S = 5.0    # the reply timeout of the untimed warm-up before the checks (not a limit)
MOTION_BUDGET_S = 30.0     # a motion is executing, or has ended, within this
CANCEL_WITHIN_S = 1.0      # after stop: the record is CANCELED
ESTOP_WITHIN_S = 1.0       # after estop: the gate is latched and the record CANCELED
CONFIRM_WITHIN_S = DEFAULTS.stop_confirm_timeout_s + 0.2  # the adapter confirms a stop / estop
RELEASE_WITHIN_S = 3.0     # after release on the operator port: the gate is no longer latched
WATCH_S = 2.0              # how long a stopped or cancelled motion is watched
EXECUTING_LEAD_S = 0.3     # a motion has been executing this long when it is stopped
POLL_S = 0.1               # status (joint samples) is asked this often
FAR_MIN_RAD = 0.3          # a named pose this far away is a motion target, else a 20 % joint-range offset
STILL_EPS = DEFAULTS.still_position_eps + NOISE_MARGIN
REACH_TOL = DEFAULTS.arrival_tolerance + NOISE_MARGIN
PLAN_END_TOL_RAD = 1e-3    # a plan-only plan ends this close to its target
PLAN_WATCH_S = 1.0         # a plan-only motion is watched this long after it ended
STILL_TAIL_S = 0.5         # a stopped arm is still over the last this many seconds of the watch
LATCHED_WATCH_S = 1.0      # after the refused motions under estop the arm is watched this long

CAPABILITIES_KEYS = ("api", "version", "robot", "instance_id", "description_sha256", "resources", "chains",
                     "end_effector", "commands", "limits", "tolerances", "frames", "units", "ports")
STATUS_KEYS = ("robot", "instance_id", "time", "stale", "joints", "tool_pose", "gripper", "gate", "motion",
               "gripper_motion")
_SHA_RE = re.compile(r"[0-9a-f]{64}")


def _number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _numbers(value: Any, length: Optional[int] = None) -> bool:
    return isinstance(value, list) and (length is None or len(value) == length) and all(_number(v) for v in value)


def _uuid4(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = uuid.UUID(value)
    except ValueError:
        return False
    return parsed.version == 4 and str(parsed) == value


def _expected_joints(chain: Chain) -> List[dict]:
    return [{"name": j.name, "lower": float(j.lower), "upper": float(j.upper), "velocity": float(j.velocity)}
            for j in chain.joints]


def _chain_faults(got: Any, desc: ArmDescription, chain_name: str) -> List[str]:
    if not isinstance(got, list) or len(got) != len(desc.chains):
        return [f"chains: expected {len(desc.chains)} chains in description order, got {got!r}"]
    faults = []
    for entry, chain in zip(got, desc.chains):
        where = f"chains.{chain.name}"
        if not isinstance(entry, dict) or entry.get("name") != chain.name:
            faults.append(f"{where}: expected an object named {chain.name!r}, got {entry!r}")
            continue
        if entry.get("commandable") is not (chain.name == chain_name):
            faults.append(f"{where}.commandable: {entry.get('commandable')!r}, expected {chain.name == chain_name}")
        joints = entry.get("joints")
        expected = _expected_joints(chain)
        if not isinstance(joints, list) or len(joints) != len(expected):
            faults.append(f"{where}.joints: expected {[j['name'] for j in expected]}, got {joints!r}")
        else:
            for g, e in zip(joints, expected):
                if g != e:
                    faults.append(f"{where}.joints.{e['name']}: {g!r}, expected {e!r}")
        if entry.get("named_poses") != list(chain.named_poses):
            faults.append(f"{where}.named_poses: {entry.get('named_poses')!r}, expected {list(chain.named_poses)}")
    return faults


def _command_faults(got: Any, has_gripper: bool) -> List[str]:
    if not isinstance(got, dict):
        return [f"commands: expected an object, got {got!r}"]
    expected = {n: s for n, s in COMMANDS.items() if has_gripper or n not in GRIPPER_CMDS}
    faults = [f"commands: {n} missing" for n in expected if n not in got]
    faults += [f"commands: {n} listed (no gripper is declared)" for n in got if n in GRIPPER_CMDS and not has_gripper]
    faults += [f"commands: {n} is not an arm_api command" for n in got if n not in COMMANDS]
    for name, spec in expected.items():
        entry = got.get(name)
        if entry is None:
            continue
        if not isinstance(entry, dict):
            faults.append(f"commands.{name}: expected an object, got {entry!r}")
            continue
        if entry.get("ports") != list(spec.ports):
            faults.append(f"commands.{name}.ports: {entry.get('ports')!r}, expected {list(spec.ports)}")
        params = entry.get("params")
        if not isinstance(params, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                   for k, v in params.items()):
            faults.append(f"commands.{name}.params: expected an object of texts, got {params!r}")
    return faults


def _limits_faults(got: Any) -> List[str]:
    if not isinstance(got, dict):
        return [f"limits: expected an object, got {got!r}"]
    faults = []
    if got.get("max_relative_step_m") != MAX_RELATIVE_STEP_M:
        faults.append(f"limits.max_relative_step_m: {got.get('max_relative_step_m')!r}, expected "
                      f"{MAX_RELATIVE_STEP_M}")
    box = got.get("workspace")
    if box is not None and not (isinstance(box, dict) and _numbers(box.get("min"), 3) and _numbers(box.get("max"), 3)):
        faults.append(f"limits.workspace: expected null or {{min: [x, y, z], max: [x, y, z]}}, got {box!r}")
    timeout = got.get("motion_timeout_s")
    if not (_number(timeout) and timeout > 0):
        faults.append(f"limits.motion_timeout_s: expected a number above 0, got {timeout!r}")
    return faults


def judge_capabilities(caps: dict, desc: ArmDescription, chain_name: str, ports: dict) -> Check:
    """``arm_api.capabilities``: every field of the reply with the right type and value for ``desc``; the detail
    names every fault found."""
    cid = "arm_api.capabilities"
    if not isinstance(caps, dict):
        return Check(cid, "FAIL", f"capabilities is not an object: {caps!r}")
    faults = [f"{k} missing" for k in CAPABILITIES_KEYS if k not in caps]
    if "api" in caps and caps["api"] != API_NAME:
        faults.append(f"api: {caps['api']!r}, expected {API_NAME!r}")
    if "version" in caps and caps["version"] != API_VERSION:
        faults.append(f"version: {caps['version']!r}, expected {API_VERSION!r}")
    if "robot" in caps and caps["robot"] != desc.name:
        faults.append(f"robot: {caps['robot']!r}, expected {desc.name!r}")
    if "instance_id" in caps and not _uuid4(caps["instance_id"]):
        faults.append(f"instance_id: {caps['instance_id']!r} is not a version-4 UUID")
    ee = caps.get("end_effector")
    if "end_effector" in caps and ee not in (None, {"kind": "gripper"}):
        faults.append(f"end_effector: {ee!r}, expected null or {{'kind': 'gripper'}}")
    if "resources" in caps:
        expected = ["arm", "gripper"] if ee is not None else ["arm"]
        if caps["resources"] != expected:
            faults.append(f"resources: {caps['resources']!r}, expected {expected} (end_effector {ee!r})")
    if "chains" in caps:
        faults += _chain_faults(caps["chains"], desc, chain_name)
    if "commands" in caps:
        faults += _command_faults(caps["commands"], ee is not None)
    if "limits" in caps:
        faults += _limits_faults(caps["limits"])
    tolerances = {k: float(v) for k, v in dataclasses.asdict(DEFAULTS).items()}
    if "tolerances" in caps and caps["tolerances"] != tolerances:
        faults.append(f"tolerances: {caps['tolerances']!r}, expected the contract defaults {tolerances}")
    if "frames" in caps and caps["frames"] != ["base"]:
        faults.append(f"frames: {caps['frames']!r}, expected ['base']")
    if "units" in caps and caps["units"] != {"position": "m", "angle": "rad"}:
        faults.append(f"units: {caps['units']!r}, expected {{'position': 'm', 'angle': 'rad'}}")
    if "ports" in caps and caps["ports"] != ports:
        faults.append(f"ports: {caps['ports']!r}, expected {ports}")
    if "description_sha256" in caps:
        sha = caps["description_sha256"]
        if not (isinstance(sha, str) and _SHA_RE.fullmatch(sha)):
            faults.append(f"description_sha256: {sha!r} is not 64 lowercase hex characters")
        elif all(k in caps for k in ("end_effector", "limits", "tolerances")):
            want = description_sha256(desc, {k: caps[k] for k in ("end_effector", "limits", "tolerances")})
            if sha != want:
                faults.append(f"description_sha256: {sha}, expected {want} (the description and this reply's "
                              f"end_effector, limits and tolerances)")
    if faults:
        return Check(cid, "FAIL", "; ".join(faults))
    return Check(cid, "PASS", f"{caps['api']} {caps['version']}, robot {caps['robot']}, resources "
                              f"{caps['resources']}, {len(caps['commands'])} commands, ports {caps['ports']}")


def judge_status(status: dict, chain: Chain, instance_id: str) -> Check:
    """``arm_api.status``: the shape of a ``status`` reply on an idle, unlatched arm with fresh parts."""
    cid = "arm_api.status"
    if not isinstance(status, dict):
        return Check(cid, "FAIL", f"status is not an object: {status!r}")
    faults = [f"{k} missing" for k in STATUS_KEYS if k not in status]
    if "instance_id" in status and status["instance_id"] != instance_id:
        faults.append(f"instance_id: {status['instance_id']!r}, expected {instance_id!r} (from capabilities)")
    if "time" in status and not _number(status["time"]):
        faults.append(f"time: {status['time']!r} is not a number")
    if "stale" in status and status["stale"] != []:
        faults.append(f"stale: {status['stale']!r}, expected [] (every part fresh)")
    names = [j.name for j in chain.joints]
    joints = status.get("joints")
    if "joints" in status:
        if not isinstance(joints, dict):
            faults.append(f"joints: expected an object, got {joints!r}")
        else:
            if joints.get("names") != names:
                faults.append(f"joints.names: {joints.get('names')!r}, expected {names} (description order)")
            if not _numbers(joints.get("positions"), len(names)):
                faults.append(f"joints.positions: expected {len(names)} numbers, got {joints.get('positions')!r}")
            if not _number(joints.get("age_s")):
                faults.append(f"joints.age_s: {joints.get('age_s')!r} is not a number")
    pose = status.get("tool_pose")
    if "tool_pose" in status:
        if not (isinstance(pose, dict) and _numbers(pose.get("position"), 3) and _numbers(pose.get("orientation"), 4)
                and pose.get("frame") == "base"):
            faults.append(f"tool_pose: expected position [x, y, z], orientation [x, y, z, w], frame base; "
                          f"got {pose!r}")
    gate = status.get("gate")
    if "gate" in status:
        if not isinstance(gate, dict):
            faults.append(f"gate: expected an object, got {gate!r}")
        else:
            if gate.get("latched") is not False:
                faults.append(f"gate.latched: {gate.get('latched')!r}, expected false")
            faults += [f"gate.{k} missing" for k in ("stop", "estop_state") if k not in gate]
    for key in ("motion", "gripper_motion", "gripper"):
        if key in status and status[key] is not None and not isinstance(status[key], dict):
            faults.append(f"{key}: expected null or an object, got {status[key]!r}")
    if faults:
        return Check(cid, "FAIL", "; ".join(faults))
    return Check(cid, "PASS", f"joints {names} fresh, gate not latched, instance_id as in capabilities")


def joint_ranges(samples: Sequence[Sequence[float]]) -> List[float]:
    """Each joint's range (max - min) over the samples; [] without samples."""
    q = np.asarray(samples, dtype=float)
    if q.size == 0:
        return []
    return [float(v) for v in q.max(axis=0) - q.min(axis=0)]


def still(samples: Sequence[Sequence[float]], eps: float = STILL_EPS) -> bool:
    """True when every joint's range over the samples is at most ``eps``."""
    return all(r <= eps for r in joint_ranges(samples))


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Max-abs joint distance."""
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def far_target(current: Sequence[float], chain: Chain, min_rad: float = FAR_MIN_RAD
               ) -> Tuple[str, Dict[str, Any], List[float]]:
    """A motion target away from ``current``: ``("move_named", {"name": n}, pose)`` for the named pose farthest from
    it (max-abs joint distance, the first such pose on a tie) when that is at least ``min_rad``; else
    ``("move_joints", {"positions": q}, q)`` with each joint moved 20 % of its range toward the middle of its range,
    inside the limits."""
    best: Optional[Tuple[float, str]] = None
    for name, pose in chain.named_poses.items():
        d = distance(pose, current)
        if best is None or d > best[0]:
            best = (d, name)
    if best is not None and best[0] >= min_rad:
        return "move_named", {"name": best[1]}, [float(v) for v in chain.named_poses[best[1]]]
    lower = [j.lower for j in chain.joints]
    upper = [j.upper for j in chain.joints]
    q = [float(v) for v in toward_middle(current, lower, upper, cap=math.inf)]
    return "move_joints", {"positions": q}, q
