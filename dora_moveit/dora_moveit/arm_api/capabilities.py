"""arm_api capabilities reply, built from the arm description (pure)."""

import dataclasses
import hashlib
import json
from typing import Optional

from dora_moveit.arm_api import API_NAME, API_VERSION, MAX_RELATIVE_STEP_M
from dora_moveit.arm_api.plans import Box
from dora_moveit.arm_api.wire import COMMANDS, GATED_CMDS, GRIPPER_CMDS
from dora_moveit.controller.messages import DEFAULTS
from dora_moveit.description.arm import ArmDescription, Chain


def commandable_chain(desc: ArmDescription, group: str = "arm") -> Chain:
    """The chain MoveGroup moves: the one named ``group``, else the first."""
    for chain in desc.chains:
        if chain.name == group:
            return chain
    return desc.chains[0]


def _joints(chain: Chain) -> list:
    return [{"name": j.name, "lower": float(j.lower), "upper": float(j.upper), "velocity": float(j.velocity)}
            for j in chain.joints]


def description_plain(desc: ArmDescription) -> dict:
    """The description as plain data for ``description_sha256`` (every number a float)."""
    return {
        "robot": desc.name,
        "chains": [{
            "name": c.name,
            "base_frame": c.mount_parent,
            "tool_xyz": [float(x) for x in c.tool_xyz] if c.tool_xyz is not None else None,
            "joints": _joints(c),
            "named_poses": {n: [float(x) for x in q] for n, q in c.named_poses.items()},
        } for c in desc.chains],
    }


def _canonical(data) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def description_sha256(desc: ArmDescription, config: dict) -> str:
    return hashlib.sha256(_canonical({"description": description_plain(desc), "config": config})).hexdigest()


def build_capabilities(desc: ArmDescription, chain_name: str, end_effector: Optional[str],
                       workspace: Optional[Box], motion_timeout_s: float, operator_port: int,
                       app_port: Optional[int], instance_id: str, managed: bool = False,
                       arrival_tolerance: Optional[float] = None) -> dict:
    """``managed``: the motion verbs list no port (arm-exec/2 is their only door). ``arrival_tolerance`` replaces
    the contract default in ``tolerances`` (the executor's value)."""
    has_gripper = end_effector is not None
    ee = {"kind": end_effector} if has_gripper else None
    limits = {
        "max_relative_step_m": MAX_RELATIVE_STEP_M,
        "workspace": workspace.as_dict() if workspace is not None else None,
        "motion_timeout_s": float(motion_timeout_s),
    }
    tolerances = {k: float(v) for k, v in dataclasses.asdict(DEFAULTS).items()}
    if arrival_tolerance is not None:
        tolerances["arrival_tolerance"] = float(arrival_tolerance)
    commands = {name: {"ports": [] if managed and name in GATED_CMDS else list(spec.ports),
                       "params": dict(spec.params)}
                for name, spec in COMMANDS.items() if has_gripper or name not in GRIPPER_CMDS}
    return {
        "api": API_NAME,
        "version": API_VERSION,
        "robot": desc.name,
        "instance_id": instance_id,
        "description_sha256": description_sha256(
            desc, {"end_effector": ee, "limits": limits, "tolerances": tolerances}),
        "resources": ["arm", "gripper"] if has_gripper else ["arm"],
        "chains": [{"name": c.name, "commandable": c.name == chain_name, "joints": _joints(c),
                    "named_poses": list(c.named_poses)} for c in desc.chains],
        "end_effector": ee,
        "commands": commands,
        "limits": limits,
        "tolerances": tolerances,
        "frames": ["base"],
        "units": {"position": "m", "angle": "rad"},
        "ports": {"operator": operator_port, "app": app_port},
    }
