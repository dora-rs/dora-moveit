"""Merge dora dataflow parts by node id (generic), plus a fragment guard.

``merge_nodes`` knows nothing about the backbone; all backbone rules live in
``check_fragment``.
"""
from typing import Any, Dict, List, Sequence, Tuple

CONTRACT_COMMAND_PORTS = ("joint_setpoint", "joint_trajectory", "stop", "estop", "release", "end_effector")
BACKBONE_IDS = (
    "arm", "arm_gate", "planning_scene", "planner", "ik_solver",
    "trajectory_executor", "app",
)


class MergeError(ValueError):
    pass


def _conflict(nid: str, field: str, src_a: str, val_a: Any, src_b: str, val_b: Any) -> MergeError:
    return MergeError(
        f"node '{nid}': {field} conflicts between {src_a} ({val_a!r}) and {src_b} ({val_b!r})"
    )


def merge_nodes(parts: Sequence[Tuple[str, List[dict]]]) -> List[dict]:
    """Merge (source, nodes) parts; same id + path + args is one node."""
    merged: Dict[str, dict] = {}
    # per node: where each input / env key was first declared, and the node's origin
    origin: Dict[str, str] = {}
    in_src: Dict[str, Dict[str, str]] = {}
    env_src: Dict[str, Dict[str, str]] = {}

    for source, nodes in parts:
        for node in nodes:
            nid = node["id"]
            if nid not in merged:
                new = {k: v for k, v in node.items()}
                if "outputs" in node:
                    new["outputs"] = list(dict.fromkeys(node["outputs"]))
                if "inputs" in node:
                    new["inputs"] = dict(node["inputs"])
                if "env" in node:
                    new["env"] = dict(node["env"])
                merged[nid] = new
                origin[nid] = source
                in_src[nid] = {k: source for k in node.get("inputs", {})}
                env_src[nid] = {k: source for k in node.get("env", {})}
                continue

            cur = merged[nid]
            first = origin[nid]
            for field, default in (("path", None), ("args", "")):
                a, b = cur.get(field, default), node.get(field, default)
                if a != b:
                    raise _conflict(nid, field, first, a, source, b)

            for out in node.get("outputs", []):
                outs = cur.setdefault("outputs", [])
                if out not in outs:
                    outs.append(out)

            for key, val in node.get("inputs", {}).items():
                ins = cur.setdefault("inputs", {})
                if key in ins:
                    if ins[key] != val:
                        raise _conflict(nid, f"inputs.{key}", in_src[nid][key], ins[key], source, val)
                else:
                    ins[key] = val
                    in_src[nid][key] = source

            for key, val in node.get("env", {}).items():
                env = cur.setdefault("env", {})
                if key in env:
                    if env[key] != val:
                        raise _conflict(nid, f"env.{key}", env_src[nid][key], env[key], source, val)
                else:
                    env[key] = val
                    env_src[nid][key] = source

    return list(merged.values())


def check_fragment(source: str, nodes: List[dict]) -> None:
    """Refuse fragment nodes that take a backbone id or emit a command-port output.

    Wiring of a fragment's outputs into backbone/arm inputs can only be seen
    once merged into a flow; that is left to the renderer and L0's wiring check.
    """
    for node in nodes:
        nid = node.get("id")
        if nid in BACKBONE_IDS:
            raise MergeError(
                f"{source}: node id '{nid}' is reserved for the core backbone; "
                f"fragments may not define it"
            )
        for out in node.get("outputs", []):
            if out in CONTRACT_COMMAND_PORTS:
                raise MergeError(
                    f"{source}: node '{nid}' has output '{out}', which is a contract "
                    f"command port name; fragments may not output command ports"
                )
