"""Checks on a generated dataflow's wiring, shared by the renderer (``render_flow`` refuses a flow that fails them)
and conformance L0 (``static.safety_wiring``, ``static.render``). Pure functions of the dataflow mapping.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Tuple

from dora_moveit.render.merge import BACKBONE_IDS, CONTRACT_COMMAND_PORTS

# The core's own nodes behind the gate; ``arm`` (the package's adapter) and ``app`` are the other two backbone ids.
SKELETON = tuple(i for i in BACKBONE_IDS if i not in ("arm", "app"))
# Backbone nodes the arm may not read: every one but the gate (its commands, gate_status) and the arm itself.
ARM_FORBIDDEN_SOURCES = tuple(i for i in BACKBONE_IDS if i not in ("arm", "arm_gate"))
EXECUTOR_OUT = ("setpoint_out", "trajectory_out")


def split_source(src: Any) -> Tuple[str, str]:
    """``(node, output)`` of an input's source: a ``node/output`` string or the long form ``{source: ...}``."""
    if isinstance(src, Mapping):
        src = src.get("source", "")
    node, _, out = str(src).partition("/")
    return node, out


def edges(dataflow: Mapping) -> List[Tuple[str, str, str, str]]:
    """``(consumer, input key, source node, source output)`` of every input that comes from a node (not a timer)."""
    out = []
    for n in dataflow.get("nodes", []):
        for key, src in (n.get("inputs") or {}).items():
            sn, so = split_source(src)
            if sn != "dora":
                out.append((n["id"], key, sn, so))
    return out


def check_safety_wiring(dataflow: Mapping) -> List[str]:
    """Problems with how a generated dataflow wires the arm's commands; empty means safe.

    - the arm's command inputs (``joint_setpoint``, ``joint_trajectory``, ``stop``, ``estop``, ``release``) come
      only from ``arm_gate``;
    - the arm reads no other core node: no ``arm`` input comes from ``planning_scene``, ``planner``,
      ``ik_solver``, ``trajectory_executor`` or ``app`` (timers, fragment nodes and ``arm_gate``'s other outputs
      are allowed);
    - nothing but the arm reads the gate's command outputs, and nothing but the gate reads the executor's
      setpoint / trajectory output;
    - no node outside the core backbone feeds an input of a core node (fragments may feed the app and the
      arm's declared non-command inputs);
    - no node outside the gate outputs a command port name;
    - a flow without the gate (``backbone: none``) has no command port at all.

    Not covered: a fragment node that reads a core output and re-emits it to an adapter input (fragments are
    package code, trusted like the adapter; docs/INTEGRATION.md).
    """
    ids = {n["id"] for n in dataflow.get("nodes", [])}
    gated = "arm_gate" in ids
    problems: List[str] = []
    for n in dataflow.get("nodes", []):
        nid = n["id"]
        for out in n.get("outputs") or []:
            if out in CONTRACT_COMMAND_PORTS and (nid != "arm_gate" or not gated):
                problems.append(f"node {nid!r} outputs {out!r}, a command port name"
                                + ("" if gated else " (a flow without arm_gate has no command port)"))
        if nid == "arm":
            for key, src in (n.get("inputs") or {}).items():
                sn, _ = split_source(src)
                if key in CONTRACT_COMMAND_PORTS and (sn != "arm_gate" or not gated):
                    problems.append(f"arm input {key!r} comes from {src!r}; command inputs may only come from "
                                    f"arm_gate" + ("" if gated else " (and this flow has none)"))
                elif sn in ARM_FORBIDDEN_SOURCES:
                    problems.append(f"arm input {key!r} comes from {src!r}; the arm may read no core node but "
                                    f"arm_gate")
    for consumer, key, sn, so in edges(dataflow):
        if sn == "arm_gate" and so in CONTRACT_COMMAND_PORTS and consumer != "arm":
            problems.append(f"node {consumer!r} input {key!r} reads arm_gate/{so}; only arm may read the gate's "
                            f"command outputs")
        if sn == "trajectory_executor" and so in EXECUTOR_OUT and consumer != "arm_gate":
            problems.append(f"node {consumer!r} input {key!r} reads trajectory_executor/{so}; only arm_gate may "
                            f"read it")
        if consumer in SKELETON and sn not in BACKBONE_IDS:
            problems.append(f"core node {consumer!r} input {key!r} comes from {sn}/{so}, a node outside the core "
                            f"backbone")
    return problems


def dataflow_problems(dataflow: Mapping) -> List[str]:
    """Problems that make it no valid dataflow: a node id twice, an input from a node or output that does not
    exist."""
    nodes = dataflow.get("nodes", [])
    problems, seen = [], set()
    for n in nodes:
        if n["id"] in seen:
            problems.append(f"node id {n['id']!r} appears twice")
        seen.add(n["id"])
    outputs = {n["id"]: n.get("outputs") for n in nodes}
    for consumer, key, sn, so in edges(dataflow):
        if sn not in outputs:
            problems.append(f"{consumer}/{key}: source node {sn!r} does not exist")
        elif so not in (outputs[sn] or []):
            problems.append(f"{consumer}/{key}: node {sn!r} declares no output {so!r}")
    return problems
