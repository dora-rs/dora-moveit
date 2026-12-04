"""Semantic comparison of two dora dataflows (a hand-written one against a rendered one).

Nodes are aligned by id. What is compared, per node: what runs (``target`` and ``args``), ``inputs``,
``outputs``, ``env`` and any other key. Order and comments do not matter. Paths (``path``, ``.py``
arguments, path-like env values: containing ``/`` or ending ``.yaml`` / ``.xml``) are resolved against the
directory of their own file. Which interpreter runs a ``.py`` file is not compared; ``path: X.py`` and
``path: <python>, args: X.py ...`` are the same target. A thin wrapper file (it only does
``from dora_moveit.<module> import main`` for a core node's entry and calls ``main()``) equals
``-m dora_moveit.nodes.<node>``. ``ROBOT_DESCRIPTION`` files that differ by path are compared by parsed content.

Pinned defaults: the renderer writes every variable a core node reads (``b`` is the rendered side). With ``ignore_pinned_defaults`` (the
default) an env variable that is only in ``b``, on a backbone node, with the value the node uses anyway when
it is unset, is not a difference; it is listed in ``Comparison.pinned_defaults``. The same holds for
``ROBOT_CONFIG_MODULE: ""`` on the node ``app`` when ``b`` gives it MoveGroup's outputs (an app with
``uses: [move_group]``, which calls ``load_config()`` like the core nodes).

A difference is the line ``<node id>: <field>: <a's value> != <b's value>`` (``(missing)`` for an absent one).
"""

from __future__ import annotations

import importlib.util
import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from dora_moveit.description.versions import CONTRACTS_ENV, VersionError, contracts_dir
from dora_moveit.ik_solver import DEFAULT_SOLVER_TYPE
from dora_moveit.nodes import NODE_MODULES
from dora_moveit.render.render import CONFIG_MODULE_ENV, MOVE_GROUP_OUTPUTS
from dora_moveit.trajectory_execution.trajectory_executor import ExecutorConfig

MISSING = "(missing)"
_IMPORT_MAIN = re.compile(r"from\s+(dora_moveit(?:\.\w+)+)\s+import\s+\(?\s*main\b")
_CALLS_MAIN = re.compile(r"^\s*main\(\)\s*$", re.MULTILINE)


class CompareError(Exception):
    pass


@dataclass
class Comparison:
    diffs: List[str] = field(default_factory=list)
    pinned_defaults: List[str] = field(default_factory=list)


def _entry_targets() -> Dict[str, str]:
    """module a core node's entry imports ``main`` from -> node id (read from the entry modules' source)."""
    out: Dict[str, str] = {}
    for nid, module in NODE_MODULES.items():
        spec = importlib.util.find_spec(module)
        if spec is None or not spec.origin:
            continue
        for target in _IMPORT_MAIN.findall(Path(spec.origin).read_text()):
            out[target] = nid
    return out


def _wrapped_node(path: Path) -> Optional[str]:
    """The core node a thin wrapper file runs, or None when the file is not such a wrapper."""
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError):
        return None
    if not _CALLS_MAIN.search(text):
        return None
    table = _entry_targets()
    nodes = {table[t] for t in _IMPORT_MAIN.findall(text) if t in table}
    unknown = [t for t in _IMPORT_MAIN.findall(text) if t not in table]
    return nodes.pop() if len(nodes) == 1 and not unknown else None


def _pathlike(value: str) -> bool:
    return "://" not in value and ("/" in value or value.endswith((".yaml", ".xml")))


def _resolve(value: str, base: Path) -> str:
    if not _pathlike(value) or value.startswith("-"):
        return value
    return os.path.normpath(str(base / value))


def _is_python(path: str) -> bool:
    return re.fullmatch(r"python[\d.]*(\.exe)?", os.path.basename(path)) is not None


def _target(node: dict, base: Path, where: str) -> Tuple[str, List[str]]:
    """(what runs, its arguments): ``module:<name>``, ``file:<abs path>`` or ``exe:<abs path>``."""
    path = node.get("path")
    if not isinstance(path, str):
        return MISSING, []
    try:
        tokens = shlex.split(str(node.get("args") or ""))
    except ValueError as exc:
        raise CompareError(f"{where}: args: {exc}") from None
    if _is_python(path):
        if tokens[:1] == ["-m"] and len(tokens) > 1:
            return f"module:{tokens[1]}", [_resolve(t, base) for t in tokens[2:]]
        if tokens and tokens[0].endswith(".py"):
            return _file_target(os.path.normpath(str(base / tokens[0])), tokens[1:], base)
        return f"exe:{path}", [_resolve(t, base) for t in tokens]
    if path.endswith(".py"):
        return _file_target(os.path.normpath(str(base / path)), tokens, base)
    return f"exe:{_resolve(path, base)}", [_resolve(t, base) for t in tokens]


def _file_target(file: str, rest: List[str], base: Path) -> Tuple[str, List[str]]:
    wrapped = _wrapped_node(Path(file))
    if wrapped is not None:
        return f"module:{NODE_MODULES[wrapped]}", [_resolve(t, base) for t in rest]
    return f"file:{file}", [_resolve(t, base) for t in rest]


def _load(path: Path) -> Dict[str, dict]:
    try:
        data = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise CompareError(f"{path}: {exc}".replace("\n", " ")) from None
    nodes = data.get("nodes") if isinstance(data, dict) else None
    if not isinstance(nodes, list) or not all(isinstance(n, dict) and "id" in n for n in nodes):
        raise CompareError(f"{path}: nodes: expected a list of nodes with an id")
    out: Dict[str, dict] = {}
    for n in nodes:
        if str(n["id"]) in out:
            raise CompareError(f"{path}: nodes: id {n['id']!r} twice")
        out[str(n["id"])] = n
    return out


def _normal(node: dict, base: Path, where: str) -> Dict[str, Any]:
    """The node as a flat ``field -> value`` mapping; absent values are simply not in it."""
    flat: Dict[str, Any] = {}
    target, args = _target(node, base, where)
    flat["target"] = target
    if args:
        flat["args"] = args
    for port, src in (node.get("inputs") or {}).items():
        flat[f"inputs.{port}"] = src
    for out in node.get("outputs") or []:
        flat[f"outputs.{out}"] = "present"
    for key, val in (node.get("env") or {}).items():
        sval = "" if val is None else str(val)
        flat[f"env.{key}"] = _resolve(sval, base)
    for key, val in node.items():
        if key not in ("id", "path", "args", "inputs", "outputs", "env"):
            flat[key] = val
    return flat


def _core_defaults() -> Dict[str, Dict[str, str]]:
    """What each backbone node uses when a variable is unset (the renderer's own constants and the executor's
    own ``from_env`` defaults)."""
    cfg = ExecutorConfig.from_env({})
    try:
        contracts = str(contracts_dir().resolve())
    except VersionError:
        contracts = ""
    common = {CONFIG_MODULE_ENV: "", CONTRACTS_ENV: contracts}
    defaults = {nid: dict(common) for nid in NODE_MODULES}
    defaults["app"] = {CONFIG_MODULE_ENV: ""}  # only for a MoveGroup app (_is_move_group_app)
    defaults["arm_gate"]["ARM_GATE_MODE"] = "local"
    defaults["planner"]["PLANNER_TYPE"] = "simple"
    defaults["ik_solver"]["IK_SOLVER_TYPE"] = DEFAULT_SOLVER_TYPE
    defaults["trajectory_executor"].update({
        "ARM_CONTROLLER_MODE": cfg.mode, "ARM_CONTROLLER_TIMING": cfg.timing,
        "EXEC_VELOCITY_SCALE": cfg.velocity_scale, "EXEC_ACCEL_SCALE": cfg.accel_scale,
        "ARRIVAL_TOLERANCE": cfg.arrival_tolerance, "ARRIVAL_TIMEOUT_S": cfg.arrival_timeout_s,
        "SETPOINT_EXPIRY_S": cfg.setpoint_expiry_s, "START_LIMIT_TOLERANCE": cfg.start_limit_tolerance})
    return defaults


def _is_move_group_app(nid: str, node: dict) -> bool:
    """The rendered ``app`` node of an app with ``uses: [move_group]`` (it has every MoveGroup output)."""
    return nid == "app" and set(MOVE_GROUP_OUTPUTS) <= set(node.get("outputs") or [])


def _is_default(nid: str, key: str, value: Any, defaults: Dict[str, Dict[str, str]]) -> bool:
    want = defaults.get(nid, {}).get(key)
    if want is None:
        return False
    if isinstance(want, (int, float)):
        try:
            return float(value) == float(want)
        except (TypeError, ValueError):
            return False
    if key == CONTRACTS_ENV and value:
        return os.path.normpath(str(value)) == os.path.normpath(want)
    return str(value) == want


def _robot_description_equal(a: str, b: str) -> bool:
    try:
        return yaml.safe_load(Path(a).read_text()) == yaml.safe_load(Path(b).read_text())
    except (OSError, yaml.YAMLError):
        return False


def _show(v: Any) -> str:
    return MISSING if v is MISSING else repr(v)


def compare(a: Path, b: Path, ignore_pinned_defaults: bool = True) -> Comparison:
    """Compare the hand-written dataflow ``a`` with the rendered one ``b``; see the module docstring."""
    a, b = Path(a), Path(b)
    nodes_a, nodes_b = _load(a), _load(b)
    defaults = _core_defaults()
    result = Comparison()
    for nid in list(nodes_a) + [n for n in nodes_b if n not in nodes_a]:
        if nid not in nodes_b:
            result.diffs.append(f"{nid}: node only in a")
            continue
        if nid not in nodes_a:
            result.diffs.append(f"{nid}: node only in b")
            continue
        fa = _normal(nodes_a[nid], a.resolve().parent, f"{a}: {nid}")
        fb = _normal(nodes_b[nid], b.resolve().parent, f"{b}: {nid}")
        order = ["target", "args"] + [p for p in ("inputs.", "outputs.", "env.")]
        keys = sorted(set(fa) | set(fb), key=lambda k: (next((i for i, p in enumerate(order) if k == p or
                                                              k.startswith(p)), len(order)), k))
        for key in keys:
            va, vb = fa.get(key, MISSING), fb.get(key, MISSING)
            if va == vb:
                continue
            if key == "env.ROBOT_DESCRIPTION" and va is not MISSING and vb is not MISSING and \
                    _robot_description_equal(va, vb):
                continue
            line = f"{nid}: {key}: {_show(va)} != {_show(vb)}"
            if key.startswith("env.") and va is MISSING and vb is not MISSING and \
                    (nid in NODE_MODULES or _is_move_group_app(nid, nodes_b[nid])):
                if ignore_pinned_defaults and _is_default(nid, key[4:], vb, defaults):
                    result.pinned_defaults.append(line)
                    continue
            result.diffs.append(line)
    return result


def compare_dataflows(a: Path, b: Path, ignore_pinned_defaults: bool = True) -> List[str]:
    """The differences between two dataflows, one ``<node id>: <field>: <a> != <b>`` line each."""
    return compare(a, b, ignore_pinned_defaults).diffs
