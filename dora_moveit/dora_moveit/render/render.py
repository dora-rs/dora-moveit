"""Render a dora dataflow from packages' manifest 1.1 declarations (docs/INTEGRATION.md).

The core places its backbone behind the safety gate and wires the package's adapter node (``arm``) and
application (``app``) to it; fragments are merged by node id (``merge.merge_nodes``). Everything that ends up
in a node's environment is written out explicitly: the adapter's ``env``, the app's ``env`` and ``vars`` (default
or set value), the core's own variables and ``ROBOT_DESCRIPTION``. Nothing written into a node is read from the
environment of the process that renders, because dora passes the shell's environment to every node and only the
values written in the dataflow override it. One exception: ``DORA_MOVEIT_CONTRACTS`` (``contracts_dir()``), when
set, chooses the contracts directory packages are loaded against and the core nodes are given; ``compare`` and
``load_package`` read it the same way.

Before a flow is returned, it must pass the checks L0 runs on it (``dora_moveit.render.wiring``: valid sources
and outputs, safety wiring), so a flow L0 would fail on those is never written.

``render_flow`` builds everything in memory; ``write_rendered`` writes ``<workspace>/flows/<name>/<name>.gen.yml``
and ``render.json`` through fsynced temporary files renamed into place, so a failed render or write leaves the
previous result as it was.

Errors are ``RenderError`` with the message ``<file>: <field>: <reason>``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

import dora_moveit
from dora_moveit.arm_api import ARRIVAL_TOLERANCE_ENV, END_EFFECTOR_ENV
from dora_moveit.description.arm import DescriptionError
from dora_moveit.description.package import MANIFEST_FILE, App, Package, PackageError
from dora_moveit.description.versions import CONTRACTS_ENV, VersionError, contracts_dir
from dora_moveit.identity import core_identity, package_commit
from dora_moveit.ik_solver import DEFAULT_SOLVER_TYPE
from dora_moveit.nodes import NODE_MODULES
from dora_moveit.render.merge import BACKBONE_IDS, CONTRACT_COMMAND_PORTS, MergeError, check_fragment, merge_nodes
from dora_moveit.render.wiring import ARM_FORBIDDEN_SOURCES, check_safety_wiring, dataflow_problems, split_source
from dora_moveit.trajectory_execution.trajectory_executor import ExecutorConfig

# Contract defaults (ContractDefaults field) -> the trajectory executor's variable: the ones the executor reads
# (ExecutorConfig.from_env). Any other tolerance cannot reach the executor, so it is refused.
TOLERANCE_ENV: Dict[str, str] = {
    "arrival_tolerance": "ARRIVAL_TOLERANCE",
    "arrival_timeout_s": "ARRIVAL_TIMEOUT_S",
    "setpoint_expiry_s": "SETPOINT_EXPIRY_S",
    "start_limit_tolerance": "START_LIMIT_TOLERANCE",
}

# Backbone timer periods, as in the hand-written real-arm flows and docs/INTEGRATION.md: the gate's tick paces
# gate_status (at least every 0.2 s) and stop / estop re-sends (every 0.2 s); the scene publishes once a second;
# the executor sends one setpoint per tick, 20 ms giving five ticks of margin on the 0.1 s setpoint expiry. The
# adapter's own tick is the package's (its ``inputs``).
GATE_TICK = "dora/timer/millis/50"
SCENE_TICK = "dora/timer/millis/1000"
EXECUTOR_TICK = "dora/timer/millis/20"

# Read by load_config() (planning scene, planner, IK, executor); empty counts as unset, and must be, since
# ROBOT_DESCRIPTION is set (both set is an error).
CONFIG_MODULE_ENV = "ROBOT_CONFIG_MODULE"

PLANNERS = ("simple", "ompl")
BACKBONES = ("full", "none")

# What an app with ``uses: [move_group]`` reads and sends (MoveGroup's full port set).
MOVE_GROUP_INPUTS: Dict[str, str] = {
    "arm_joint_state": "arm/arm_joint_state",
    "gate_status": "arm_gate/gate_status",
    "plan_status": "planner/plan_status",
    "trajectory": "planner/trajectory",
    "execution_status": "trajectory_executor/execution_status",
    "ik_solution": "ik_solver/ik_solution",
    "ik_status": "ik_solver/ik_status",
    "command_result": "planning_scene/command_result",
}
MOVE_GROUP_OUTPUTS = ["plan_request", "ik_request", "scene_command", "stop_request", "estop_request",
                      "release_request", "cartesian_trajectory"]
# What any other app reads; it sends nothing to the core.
PLAIN_APP_INPUTS: Dict[str, str] = {"arm_joint_state": "arm/arm_joint_state", "arm_status": "arm/arm_status"}
ADAPTER_OUTPUTS = ["arm_joint_state", "arm_status"]
# arm-exec/2 seq-checks both arm streams, and with dora's default queue of 10 a dropped message would read as a
# sequence gap: the app's inputs from these sources are written in the long form with this queue size.
ARM_STREAM_QUEUE_SOURCES = ("arm/arm_joint_state", "arm/arm_status")
ARM_STREAM_QUEUE_SIZE = 100
# Never queue_policy: backpressure here. In dora 1.1 that pins the adapter's output to the daemon path, where a
# consumer whose queue is full holds the adapter's send_output (dora-daemon: up to 60 s): an app above the adapter
# (arm_command included) must never stall the arm's control loop. The cost: dora's direct zenoh path can drop a
# message under congestion, which the stamps show as a gap; arm_command's evidence then answers BACKEND_UNCONFIRMED
# SEQ_GAP (never a positive), and the gateway revokes again for a fresh window (docs/ARM_EXEC.md).
# What MoveGroup sends to the gate when the adapter declares an end effector (manifest 1.2).
MOVE_GROUP_GRIPPER_OUTPUT = "end_effector_request"

PLACEHOLDERS = ("@PKG@", "@WORKSPACE@", "@FLOW_DIR@", "@MODEL@")
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_ID_LINE = "# render id: "
# kind -> (Package attribute, manifest key under provides, what it is called in a message)
_KINDS: Dict[str, Tuple[str, str, str]] = {
    "arm": ("provides_arms", "arms", "arms"),
    "adapter": ("adapters", "adapters", "adapter nodes"),
    "app": ("apps", "apps", "apps"),
    "fragment": ("fragments", "fragments", "fragments"),
    "flow": ("flows", "flows", "flows"),
}


class RenderError(ValueError):
    """A flow cannot be rendered; the message is ``<file>: <field>: <reason>``."""


@dataclass
class FlowRequest:
    adapter: str
    app: str
    fragments: Tuple[str, ...] = ()
    set: Dict[str, str] = field(default_factory=dict)
    planner: str = "simple"
    backbone: str = "full"
    name: Optional[str] = None


@dataclass
class Rendered:
    name: str
    dataflow: Dict[str, Any]
    text: str
    record: Dict[str, Any]
    render_id: str


# ------------------------------------------------------------------------------------------------ packages


def _manifest(pkg: Package) -> Path:
    return pkg.root / MANIFEST_FILE


def _manifests(packages: Sequence[Package]) -> str:
    return ", ".join(str(_manifest(p)) for p in packages)


def _check_unique(packages: Sequence[Package]) -> None:
    for kind, (attr, key, _) in _KINDS.items():
        owner: Dict[str, Package] = {}
        for pkg in packages:
            for name in getattr(pkg, attr):
                if name in owner:
                    first = owner[name]
                    raise RenderError(
                        f"{_manifest(pkg)}: provides.{key}.{name}: {kind} {name!r} is declared in package "
                        f"{first.name!r} ({_manifest(first)}) and in package {pkg.name!r}; names must be unique "
                        f"across the packages of a flow")
                owner[name] = pkg


def find(packages: Sequence[Package], kind: str, name: str) -> Tuple[Package, Any]:
    """The package declaring ``kind`` ``name`` and the declaration; an error names the packages searched."""
    if kind not in _KINDS:
        raise RenderError(f"find: kind: {kind!r}, expected one of {list(_KINDS)}")
    attr, key, label = _KINDS[kind]
    hits = [(p, getattr(p, attr)[name]) for p in packages if name in getattr(p, attr)]
    if len(hits) > 1:
        names = " and ".join(f"package {p.name!r} ({_manifest(p)})" for p, _ in hits)
        raise RenderError(f"{_manifest(hits[0][0])}: provides.{key}.{name}: {kind} {name!r} is declared in {names}; "
                          f"names must be unique across the packages of a flow")
    if hits:
        return hits[0]
    pkg_names = [p.name for p in packages]
    if not any(getattr(p, attr) for p in packages):
        which = "this package declares" if len(packages) == 1 else f"none of the packages {pkg_names} declares"
        raise RenderError(f"{_manifests(packages)}: provides.{key}: {which} no {label} (manifest 1.1 "
                          f"provides.{key}); needed for {kind} {name!r}")
    have = {p.name: sorted(getattr(p, attr)) for p in packages}
    raise RenderError(f"{_manifests(packages)}: provides.{key}.{name}: no {kind} {name!r} in packages {pkg_names} "
                      f"(have: {have})")


def request_from_preset(packages: Sequence[Package], flow_name: str) -> FlowRequest:
    _, preset = find(packages, "flow", flow_name)
    return FlowRequest(adapter=preset.adapter, app=preset.app, fragments=tuple(preset.fragments),
                       set=dict(preset.set), planner=preset.planner, backbone=preset.backbone, name=flow_name)


# ------------------------------------------------------------------------------------------------ helpers


class _Expander:
    """Expands the placeholders to absolute paths; ``@PKG@`` is the root of the package the text comes from."""

    def __init__(self, workspace: Path, flow_dir: Path, model: Optional[Path]):
        self.workspace, self.flow_dir, self.model = workspace, flow_dir, model

    def __call__(self, text: str, pkg: Package, file: Path, where: str) -> str:
        if "@" not in text:
            return text
        if "@MODEL@" in text:
            if self.model is None:
                raise RenderError(f"{file}: {where}: @MODEL@ is used, but the flow's adapter declares no model")
            text = text.replace("@MODEL@", str(self.model))
        return (text.replace("@PKG@", str(pkg.root)).replace("@WORKSPACE@", str(self.workspace))
                .replace("@FLOW_DIR@", str(self.flow_dir)))


def _executable(path: str, args: str, python: str) -> Dict[str, str]:
    """``path``/``args`` of a node run from a file: a ``.py`` file runs with the rendering interpreter (dora would
    otherwise pick one itself, which depends on the shell, e.g. ``VIRTUAL_ENV``); anything else as it is."""
    if path.endswith(".py"):
        return {"path": python, "args": shlex.quote(path) + (f" {args}" if args else "")}
    return {"path": path, **({"args": args} if args else {})}


def _run_target(path: Optional[Path], module: Optional[str], args: str, python: str) -> Dict[str, str]:
    if module is not None:
        return {"path": python, "args": f"-m {module}" + (f" {args}" if args else "")}
    return _executable(str(path), args, python)


def _fmt(value: float) -> str:
    return repr(float(value))


def _executor_env(mode: str, tolerances: Mapping[str, float], where: str) -> Dict[str, str]:
    """Every variable ``ExecutorConfig.from_env`` reads, from its own defaults (contract DEFAULTS for the
    tolerances) with the adapter's mode and tolerances applied. ``EXEC_INTERP_SPEED`` is obsolete and only warned
    about when present, so it is left out. ``ARM_CONTROLLER_TIMING`` stays at its default ("exact"): the manifest
    has no key for it in A3."""
    given = {"ARM_CONTROLLER_MODE": mode, **{TOLERANCE_ENV[k]: _fmt(v) for k, v in tolerances.items()}}
    try:
        cfg = ExecutorConfig.from_env(given)
    except ValueError as exc:
        raise RenderError(f"{where}: {exc}") from None
    return {
        CONFIG_MODULE_ENV: "",
        "ARM_CONTROLLER_MODE": cfg.mode,
        "ARM_CONTROLLER_TIMING": cfg.timing,
        "EXEC_VELOCITY_SCALE": _fmt(cfg.velocity_scale),
        "EXEC_ACCEL_SCALE": _fmt(cfg.accel_scale),
        "ARRIVAL_TOLERANCE": _fmt(cfg.arrival_tolerance),
        "ARRIVAL_TIMEOUT_S": _fmt(cfg.arrival_timeout_s),
        "SETPOINT_EXPIRY_S": _fmt(cfg.setpoint_expiry_s),
        "START_LIMIT_TOLERANCE": _fmt(cfg.start_limit_tolerance),
    }


def _core_identity() -> Dict[str, Any]:
    """The core's identity for ``render.json`` (see ``dora_moveit.identity``)."""
    return dict(core_identity())


def compute_render_id(text: str, record: Mapping[str, Any]) -> str:
    """16 hex digits of sha256 over the dataflow text without its id line, then ``render.json`` without the id."""
    body = text.split("\n", 1)[1] if text.startswith(_ID_LINE) else text
    rec = {k: v for k, v in record.items() if k != "render_id"}
    return hashlib.sha256((body + json.dumps(rec, sort_keys=True)).encode("utf-8")).hexdigest()[:16]


def _command(packages: Sequence[Package], workspace: Path, req: FlowRequest, name: str) -> str:
    """The renderer's command line for this flow, in the explicit form (the same for ``--flow`` and the fields)."""
    argv = ["dora-moveit-render"]
    for p in packages:
        argv += ["--package", str(p.root)]
    argv += ["--workspace", str(workspace), "--adapter", req.adapter, "--app", req.app]
    for f in req.fragments:
        argv += ["--fragment", f]
    argv += ["--planner", req.planner, "--name", name]
    for k in sorted(req.set):
        argv += ["--set", f"{k}={req.set[k]}"]
    return shlex.join(argv)


# ------------------------------------------------------------------------------------------------ fragments


def _load_fragment(pkg: Package, fname: str, file: Path, expand: _Expander, python: str) -> List[dict]:
    source = f"fragment:{fname}"
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RenderError(f"{file}: nodes: cannot read {source}: {exc}") from None
    if not isinstance(data, dict) or set(data) != {"nodes"} or not isinstance(data["nodes"], list):
        raise RenderError(f"{file}: nodes: {source}: a fragment is a dataflow with only a list under `nodes:`")
    nodes: List[dict] = []
    for i, raw in enumerate(data["nodes"]):
        if not isinstance(raw, dict) or not isinstance(raw.get("id"), str) or not raw["id"]:
            raise RenderError(f"{file}: nodes[{i}]: {source}: every node needs a string id")
        nid = raw["id"]
        args = expand(str(raw["args"]), pkg, file, f"nodes.{nid}.args") if "args" in raw else ""
        node: Dict[str, Any] = {"id": nid}
        if "path" in raw:
            node.update(_executable(_fragment_path(pkg, file, nid, str(raw["path"]), expand), args, python))
        elif args:
            node["args"] = args
        node.update({k: v for k, v in raw.items() if k not in ("id", "path", "args")})
        if "env" in node:
            if not isinstance(node["env"], dict):
                raise RenderError(f"{file}: nodes.{nid}.env: expected a mapping")
            node["env"] = {str(k): expand(str(v), pkg, file, f"nodes.{nid}.env.{k}") for k, v in node["env"].items()}
        for key in ("inputs", "outputs"):
            if key in node and not isinstance(node[key], dict if key == "inputs" else list):
                raise RenderError(f"{file}: nodes.{nid}.{key}: expected a {'mapping' if key == 'inputs' else 'list'}")
        nodes.append(node)
    try:
        check_fragment(source, nodes)
    except MergeError as exc:
        raise RenderError(f"{file}: nodes: {exc}") from None
    return nodes


def _fragment_path(pkg: Package, file: Path, nid: str, raw: str, expand: _Expander) -> str:
    """Relative to the fragment file and inside the package; a bare name that is no file there (an executable
    on PATH, or ``dynamic``) stays as written."""
    text = expand(raw, pkg, file, f"nodes.{nid}.path")
    p = Path(text)
    if p.is_absolute():
        return text
    target = (file.parent / p).resolve()
    if "/" not in text and not target.exists():
        return text
    if not target.is_relative_to(pkg.root):
        raise RenderError(f"{file}: nodes.{nid}.path: {raw} is outside the package")
    return str(target)


def check_backbone_sources(nodes: Sequence[dict], fragment_nodes: Mapping[str, Tuple[str, Path]],
                           adapter_inputs: Mapping[str, str]) -> None:
    """Refuse a fragment node feeding an input of the backbone or the arm, except an ``arm`` input the adapter
    declares in its manifest ``inputs`` that is not a contract command port.

    ``fragment_nodes``: node id -> (source such as ``fragment:camera``, fragment file).
    """
    guarded = [i for i in BACKBONE_IDS if i != "app"]  # the app may read fragments (manifest apps.<name>.inputs)
    for node in nodes:
        nid = node.get("id")
        if nid not in guarded:
            continue
        for key, src in (node.get("inputs") or {}).items():
            src_id = str(src).split("/", 1)[0]
            if src_id not in fragment_nodes:
                continue
            if nid == "arm" and key in adapter_inputs and key not in CONTRACT_COMMAND_PORTS:
                continue
            source, file = fragment_nodes[src_id]
            raise RenderError(
                f"{file}: nodes.{src_id}: {source} node '{src_id}' feeds {nid}/{key} (from {src}); fragment "
                f"outputs may not feed the core backbone or the arm's command inputs (an extra arm input must be "
                f"declared in the adapter's manifest inputs and must not be a contract command port)")


# ------------------------------------------------------------------------------------------------ render


def render_flow(packages: Sequence[Package], req: FlowRequest, workspace: Path, python: str = sys.executable,
                extra_tolerances: Optional[Dict[str, float]] = None, app_override: Optional[App] = None) -> Rendered:
    """Render the flow in memory. ``extra_tolerances`` (for L2) override the adapter's ``tolerances``.

    ``app_override``: an app that belongs to the core rather than to a package (the conformance L2 app); it is
    used instead of looking ``req.app`` up in the packages, and ``req.app`` must be its name. Its placeholders
    expand as the adapter package's (``@PKG@`` is the adapter's package root); ``render.json`` records its
    package as null."""
    packages = list(packages)
    if not packages:
        raise RenderError("render: --package: no package given")
    _check_unique(packages)
    name = req.name or req.adapter
    flow = f"flow {name}"
    if not _NAME.fullmatch(name):
        raise RenderError(f"{flow}: name: {name!r} is not a usable directory name (letters, digits, _ . -)")
    if req.planner not in PLANNERS:
        raise RenderError(f"{flow}: planner: {req.planner!r}, expected one of {list(PLANNERS)}")
    if req.backbone not in BACKBONES:
        raise RenderError(f"{flow}: backbone: {req.backbone!r}, expected one of {list(BACKBONES)}")
    if not os.path.isabs(python):
        raise RenderError(f"{flow}: python: {python!r} is not an absolute path")
    workspace = Path(workspace).resolve()
    flow_dir = workspace / "flows" / name
    full = req.backbone == "full"

    a_pkg, adapter = find(packages, "adapter", req.adapter)
    a_man, a_where = _manifest(a_pkg), f"provides.adapters.{adapter.name}"
    if app_override is not None:
        if req.app != app_override.name:
            raise RenderError(f"{flow}: app: {req.app!r} is not the app_override's name {app_override.name!r}")
        p_pkg, app = a_pkg, app_override
        p_man, p_where = Path(f"<core app {app.name}>"), "app"
    else:
        p_pkg, app = find(packages, "app", req.app)
        p_man, p_where = _manifest(p_pkg), f"provides.apps.{app.name}"

    if adapter.kind == "read" and full:
        raise RenderError(f"{a_man}: {a_where}.kind: an adapter of kind read observes only and has no mode; "
                          f"{flow} needs backbone none")
    if adapter.kind != "read" and not full:
        raise RenderError(f"{a_man}: {a_where}.kind: backbone none needs an adapter of kind read, "
                          f"{adapter.name!r} is {adapter.kind}")
    if not full and "move_group" in app.uses:
        raise RenderError(f"{p_man}: {p_where}.uses: move_group needs the core backbone; {flow} has backbone none")

    # The arm description: absolute, and loadable.
    description = a_pkg.provides_arms[adapter.arm]
    try:
        a_pkg.arm(adapter.arm)
    except (PackageError, DescriptionError, OSError) as exc:
        raise RenderError(str(exc).replace("\n", " ")) from None
    desc = str(description)

    # Tolerances -> executor variables.
    for key in adapter.tolerances:
        if key not in TOLERANCE_ENV:
            raise RenderError(f"{a_man}: {a_where}.tolerances.{key}: the executor does not read this field "
                              f"(it reads {list(TOLERANCE_ENV)})")
    tolerances = dict(adapter.tolerances)
    for key, val in (extra_tolerances or {}).items():
        if key not in TOLERANCE_ENV:
            raise RenderError(f"{flow}: tolerances.{key}: the executor does not read this field "
                              f"(it reads {list(TOLERANCE_ENV)})")
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
            raise RenderError(f"{flow}: tolerances.{key}: expected a positive finite number, got {val!r}")
        tolerances[key] = float(val)

    # App variables: every declared one is written, with its default or the set value.
    for key, val in req.set.items():
        var = app.vars.get(key)
        if var is None:
            raise RenderError(f"{p_man}: {p_where}.vars: {key} is not declared (has {sorted(app.vars)}); only "
                              f"declared variables can be set")
        if var.values is not None and val not in var.values:
            raise RenderError(f"{p_man}: {p_where}.vars.{key}: {val!r} is not one of {list(var.values)}")
    var_values = {k: req.set.get(k, v.default) for k, v in app.vars.items()}
    for key in app.vars:
        if key in app.env:
            raise RenderError(f"{p_man}: {p_where}.env.{key}: also declared in vars; give it in one place")

    for man, where, env in ((a_man, f"{a_where}.env", adapter.env), (p_man, f"{p_where}.env", app.env)):
        if "ROBOT_DESCRIPTION" in env:
            raise RenderError(f"{man}: {where}.ROBOT_DESCRIPTION: set by the renderer to the arm's description; "
                              f"a package may not set it")
    if "move_group" in app.uses:
        for where, names in (("env", app.env), ("vars", app.vars)):
            if CONFIG_MODULE_ENV in names:
                raise RenderError(f"{p_man}: {p_where}.{where}.{CONFIG_MODULE_ENV}: set (empty) by the renderer for "
                                  f"an app with uses: [move_group]; MoveGroup reads ROBOT_DESCRIPTION")
            if ARRIVAL_TOLERANCE_ENV in names:
                raise RenderError(f"{p_man}: {p_where}.{where}.{ARRIVAL_TOLERANCE_ENV}: set by the renderer to the "
                                  f"executor's arrival tolerance")
            if END_EFFECTOR_ENV in names:
                raise RenderError(f"{p_man}: {p_where}.{where}.{END_EFFECTOR_ENV}: set by the renderer from the "
                                  f"adapter's end_effector declaration")
    for var in adapter.pinned:
        if var not in adapter.env:
            raise RenderError(f"{a_man}: {a_where}.pinned: {var} not in env")

    expand = _Expander(workspace, flow_dir, adapter.model)

    # ---- the adapter: arm
    arm_inputs = {k: v for k, v in adapter.inputs.items()}
    if full:
        motion = "joint_setpoint" if adapter.mode == "setpoint" else "joint_trajectory"
        for port in (motion, "stop", "estop", "release"):
            arm_inputs.setdefault(port, f"arm_gate/{port}")
    gripper = full and adapter.end_effector is not None
    if gripper:
        arm_inputs.setdefault("end_effector", "arm_gate/end_effector")
    arm = {"id": "arm",
           **_run_target(adapter.path, adapter.module,
                         expand(adapter.args, a_pkg, a_man, f"{a_where}.args"), python),
           "inputs": arm_inputs,
           "outputs": list(dict.fromkeys(ADAPTER_OUTPUTS + list(adapter.outputs))),
           "env": {"ROBOT_DESCRIPTION": desc,
                   **{k: expand(v, a_pkg, a_man, f"{a_where}.env.{k}") for k, v in adapter.env.items()}}}

    # ---- the core backbone
    mg = "move_group" in app.uses
    core: List[dict] = []
    executor_env: Dict[str, str] = {}
    if full:
        setpoint = adapter.mode == "setpoint"

        # Every variable a core node reads is written, so the shell that runs dora cannot change it: the
        # description and the contracts directory this core renders with (all), then per node below.
        try:
            contracts = str(contracts_dir().resolve())
        except VersionError as exc:
            raise RenderError(f"{flow}: {CONTRACTS_ENV}: {exc}") from None

        def core_node(nid: str, inputs: Dict[str, str], outputs: List[str], env: Dict[str, str]) -> dict:
            return {"id": nid, "path": python, "args": f"-m {NODE_MODULES[nid]}", "inputs": inputs,
                    "outputs": outputs, "env": {"ROBOT_DESCRIPTION": desc, CONTRACTS_ENV: contracts, **env}}

        requests = {r: f"app/{r}" for r in ("stop_request", "estop_request", "release_request")} if mg else {}
        if gripper and mg:
            requests["end_effector_in"] = f"app/{MOVE_GROUP_GRIPPER_OUTPUT}"
        executor_env = _executor_env(adapter.mode, tolerances, f"{a_man}: {a_where}")
        core = [
            core_node("arm_gate",
                      {("setpoint_in" if setpoint else "trajectory_in"):
                       f"trajectory_executor/{'setpoint_out' if setpoint else 'trajectory_out'}",
                       **requests, "arm_status": "arm/arm_status", "tick": GATE_TICK},
                      ["joint_setpoint" if setpoint else "joint_trajectory", "stop", "estop", "release", "halt",
                       "gate_status", *(["end_effector"] if gripper else [])],
                      {"ARM_GATE_MODE": "local"}),
            core_node("planning_scene",
                      {"robot_state": "arm/arm_joint_state",
                       **({"scene_command": "app/scene_command"} if mg else {}), "tick": SCENE_TICK},
                      ["scene_update", "command_result"], {CONFIG_MODULE_ENV: ""}),
            core_node("planner",
                      {**({"plan_request": "app/plan_request"} if mg else {}),
                       "scene_update": "planning_scene/scene_update"},
                      ["trajectory", "plan_status"], {"PLANNER_TYPE": req.planner, CONFIG_MODULE_ENV: ""}),
            core_node("ik_solver",
                      {"joint_state": "arm/arm_joint_state", **({"ik_request": "app/ik_request"} if mg else {})},
                      ["ik_solution", "ik_status"],
                      {"IK_SOLVER_TYPE": DEFAULT_SOLVER_TYPE, CONFIG_MODULE_ENV: ""}),
            core_node("trajectory_executor",
                      {"trajectory": "planner/trajectory", "arm_joint_state": "arm/arm_joint_state",
                       "arm_status": "arm/arm_status", "halt": "arm_gate/halt",
                       **({"cartesian_trajectory": "app/cartesian_trajectory"} if mg else {}),
                       "tick": EXECUTOR_TICK},
                      ["setpoint_out" if setpoint else "trajectory_out", "execution_status"], executor_env),
        ]

    # ---- the app
    app_inputs = dict(MOVE_GROUP_INPUTS if mg else PLAIN_APP_INPUTS)
    for key, src in app.inputs.items():
        if key in app_inputs:
            raise RenderError(f"{p_man}: {p_where}.inputs.{key}: the core wires this input "
                              f"({app_inputs[key]}); choose another name")
        app_inputs[key] = src
    app_inputs = {k: ({"source": v, "queue_size": ARM_STREAM_QUEUE_SIZE} if v in ARM_STREAM_QUEUE_SOURCES else v)
                  for k, v in app_inputs.items()}
    app_node = {"id": "app",
                **_run_target(app.path, app.module, expand(app.args, p_pkg, p_man, f"{p_where}.args"), python),
                "inputs": app_inputs}
    if mg:
        app_node["outputs"] = list(MOVE_GROUP_OUTPUTS) + ([MOVE_GROUP_GRIPPER_OUTPUT] if gripper else [])
    # MoveGroup calls load_config(), like the core nodes: ROBOT_CONFIG_MODULE written empty, so one exported in the
    # shell cannot make it fail (both set) or change its config.
    app_node["env"] = {"ROBOT_DESCRIPTION": desc, **({CONFIG_MODULE_ENV: ""} if mg else {}),
                       **({END_EFFECTOR_ENV: adapter.end_effector} if mg and gripper else {}),
                       **({ARRIVAL_TOLERANCE_ENV: executor_env["ARRIVAL_TOLERANCE"]} if mg else {}),
                       **{k: expand(v, p_pkg, p_man, f"{p_where}.env.{k}") for k, v in app.env.items()},
                       **{k: expand(v, p_pkg, p_man, f"{p_where}.vars.{k}") for k, v in var_values.items()}}

    # ---- fragments
    if len(set(req.fragments)) != len(req.fragments):
        raise RenderError(f"{flow}: fragments: {list(req.fragments)} names a fragment twice")
    parts: List[Tuple[str, List[dict]]] = [("adapter:" + adapter.name, [arm]), ("core", core),
                                           ("app:" + app.name, [app_node])]
    fragment_nodes: Dict[str, Tuple[str, Path]] = {}
    fragment_record = []
    for fname in req.fragments:
        f_pkg, f_file = find(packages, "fragment", fname)
        fnodes = _load_fragment(f_pkg, fname, f_file, expand, python)
        for n in fnodes:
            fragment_nodes.setdefault(n["id"], (f"fragment:{fname}", f_file))
        parts.append((f"fragment:{fname}", fnodes))
        fragment_record.append({"name": fname, "package": f_pkg.name, "path": str(f_file)})
    try:
        nodes = merge_nodes(parts)
    except MergeError as exc:
        raise RenderError(f"{flow}: nodes: {exc}") from None

    check_backbone_sources(nodes, fragment_nodes, adapter.inputs)
    for key, src in adapter.inputs.items():
        if key in CONTRACT_COMMAND_PORTS:
            raise RenderError(f"{a_man}: {a_where}.inputs.{key}: {key} is a contract command port; only the core "
                              f"wires it (from arm_gate), and not at all in a read-only flow")
        src_id = split_source(src)[0]
        if src_id in ARM_FORBIDDEN_SOURCES:
            raise RenderError(f"{a_man}: {a_where}.inputs.{key}: adapter {adapter.name!r} reads {src}, an output of "
                              f"the core's {src_id!r}; the arm reads the core only through arm_gate")

    # The checks L0 runs on a rendered flow (static.render, static.safety_wiring): a flow that would fail them is
    # never returned, so the CLI never writes one.
    dataflow = {"nodes": nodes}
    problems = dataflow_problems(dataflow) + check_safety_wiring(dataflow)
    if problems:
        raise RenderError(f"{flow}: nodes: " + "; ".join(problems))

    core_id = _core_identity()
    command = _command(packages, workspace, req, name)
    body = ("# Generated by the dora-moveit renderer (dora-moveit-render); do not edit by hand. Regenerate with:\n"
            f"#   {command}\n"
            + yaml.safe_dump(dataflow, sort_keys=False, default_flow_style=False, width=4096))

    pkg_records = []
    for p in packages:
        commit = package_commit(p.root, core_id["commit"])
        pkg_records.append({"name": p.name, "path": str(p.root), "commit": commit,
                            "manifest_version": f"{p.manifest_version[0]}.{p.manifest_version[1]}",
                            "requires": dict(p.requires), "requires_ok": True})  # load_package checked them
    record: Dict[str, Any] = {
        "name": name,
        "command": command,
        "core": core_id,
        "packages": pkg_records,
        "arm": {"name": adapter.arm, "package": a_pkg.name, "description": desc},
        "adapter": {"name": adapter.name, "package": a_pkg.name, "kind": adapter.kind, "mode": adapter.mode,
                    "pinned": list(adapter.pinned)},
        "app": {"name": app.name, "package": None if app_override is not None else p_pkg.name,
                "uses": list(app.uses)},
        "fragments": fragment_record,
        "set": dict(req.set),
        "planner": req.planner,
        "backbone": req.backbone,
        "tolerances": tolerances,
        "python": python,
        "workspace": str(workspace),
        "flow_dir": str(flow_dir),
        "env": {n["id"]: dict(n["env"]) for n in nodes if n.get("env")},
    }
    render_id = compute_render_id(body, record)
    record["render_id"] = render_id
    return Rendered(name=name, dataflow=dataflow, text=f"{_ID_LINE}{render_id}\n{body}", record=record,
                    render_id=render_id)


# ------------------------------------------------------------------------------------------------ write


def write_rendered(r: Rendered, workspace: Path) -> Path:
    """Write ``<workspace>/flows/<name>/<name>.gen.yml`` and ``render.json``: each to an fsynced temporary file
    first, then renamed into place; on any error the previous files stay and no temporary file is left."""
    workspace = Path(workspace).resolve()
    if r.record.get("workspace") != str(workspace):
        raise RenderError(f"flow {r.name}: workspace: rendered for {r.record.get('workspace')}, not {workspace}")
    flow_dir = workspace / "flows" / r.name
    flow_dir.mkdir(parents=True, exist_ok=True)
    target = flow_dir / f"{r.name}.gen.yml"
    contents = [(flow_dir / "render.json", json.dumps(r.record, indent=2, sort_keys=True) + "\n"), (target, r.text)]
    temps: List[Tuple[str, Path]] = []
    try:
        for dest, text in contents:
            fd, tmp = tempfile.mkstemp(dir=flow_dir, prefix=f".{dest.name}.", suffix=".tmp")
            temps.append((tmp, dest))
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
        for tmp, dest in temps:
            os.replace(tmp, dest)
        dir_fd = os.open(flow_dir, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        for tmp, _ in temps:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return target
