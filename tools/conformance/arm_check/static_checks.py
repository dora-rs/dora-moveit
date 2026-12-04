"""L0: static checks of the packages (no dora needed). ``run_static`` returns one ``Check`` per check id.

Everything is rendered in memory (``render_flow`` writes nothing); the last check proves that neither the renders
nor the checks wrote into the core checkout.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from dora_moveit.description.arm import DescriptionError
from dora_moveit.description.package import Package, PackageError, load_package
from dora_moveit.description.ports import load_port_types
from dora_moveit.render.merge import BACKBONE_IDS, CONTRACT_COMMAND_PORTS
from dora_moveit.render.render import (
    ADAPTER_OUTPUTS,
    TOLERANCE_ENV,
    FlowRequest,
    Rendered,
    RenderError,
    render_flow,
    request_from_preset,
)

from arm_check.report import Check

# The core's own nodes behind the gate; ``arm`` (the package's adapter) and ``app`` are the other two backbone ids.
SKELETON = tuple(i for i in BACKBONE_IDS if i not in ("arm", "app"))
EXECUTOR_OUT = ("setpoint_out", "trajectory_out")


def _split(src: str) -> Tuple[str, str]:
    node, _, out = str(src).partition("/")
    return node, out


def _edges(dataflow: Mapping) -> List[Tuple[str, str, str, str]]:
    """``(consumer, input key, source node, source output)`` of every input that comes from a node (not a timer)."""
    out = []
    for n in dataflow.get("nodes", []):
        for key, src in (n.get("inputs") or {}).items():
            sn, so = _split(src)
            if sn != "dora":
                out.append((n["id"], key, sn, so))
    return out


# ------------------------------------------------------------------------------------------------ wiring


def check_safety_wiring(dataflow: Mapping) -> List[str]:
    """Problems with how a generated dataflow wires the arm's commands; empty means safe.

    - the arm's command inputs (``joint_setpoint``, ``joint_trajectory``, ``stop``, ``estop``, ``release``) come
      only from ``arm_gate``;
    - nothing but the arm reads the gate's command outputs, and nothing but the gate reads the executor's
      setpoint / trajectory output;
    - no node outside the core backbone feeds an input of a core node (fragments may feed the app and the
      arm's declared non-command inputs);
    - no node outside the gate outputs a command port name;
    - a flow without the gate (``backbone: none``) has no command port at all.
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
                sn, _ = _split(src)
                if key in CONTRACT_COMMAND_PORTS and (sn != "arm_gate" or not gated):
                    problems.append(f"arm input {key!r} comes from {src!r}; command inputs may only come from "
                                    f"arm_gate" + ("" if gated else " (and this flow has none)"))
    for consumer, key, sn, so in _edges(dataflow):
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


def check_safety_env(dataflow: Mapping, pinned: Sequence[str]) -> List[str]:
    """Problems with the adapter's pinned variables in a generated dataflow: each must be written, with a value,
    in the ``arm`` node's env (a shell variable of the same name must not decide)."""
    arm = next((n for n in dataflow.get("nodes", []) if n["id"] == "arm"), None)
    if arm is None:
        return ["the dataflow has no arm node"]
    env = arm.get("env") or {}
    problems = []
    for var in pinned:
        if var not in env:
            problems.append(f"pinned variable {var} is not written in the arm node's env")
        elif not str(env[var]).strip():
            problems.append(f"pinned variable {var} has no value in the arm node's env")
    return problems


# ------------------------------------------------------------------------------------------------ the core snapshot


def _git_status(root: Path) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def _mtimes(root: Path) -> Dict[str, Tuple[int, int]]:
    snap = {}
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git")]
        for f in files:
            p = Path(base) / f
            try:
                st = p.lstat()
            except OSError:
                continue
            snap[str(p.relative_to(root))] = (st.st_mtime_ns, st.st_size)
    return snap


class CoreSnapshot:
    """The core checkout as it is now: ``git status --porcelain --untracked-files=all`` (ignored files do not
    count), or, when it is not a git checkout, the modification times of its files outside ``__pycache__``."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.git = _git_status(self.root)
        self.files = None if self.git is not None else _mtimes(self.root)

    def diff(self, after: "CoreSnapshot") -> List[str]:
        if self.git is not None and after.git is not None:
            before, now = set(self.git.splitlines()), set(after.git.splitlines())
            return sorted(f"git status: {line}" for line in (before ^ now))
        a, b = self.files or _mtimes(self.root), after.files or _mtimes(self.root)
        return sorted([f"new file: {k}" for k in b.keys() - a.keys()] + [f"removed file: {k}" for k in a.keys() - b.keys()]
                      + [f"modified file: {k}" for k in a.keys() & b.keys() if a[k] != b[k]])


# ------------------------------------------------------------------------------------------------ the checks


def _skip(ids: Sequence[str], why: str) -> List[Check]:
    return [Check(i, "SKIP", why) for i in ids]


def _verdict(cid: str, problems: List[str], ok: str) -> Check:
    return Check(cid, "FAIL", "; ".join(problems)) if problems else Check(cid, "PASS", ok)


def _find_arm(packages: Sequence[Package], arm: str) -> Optional[Package]:
    return next((p for p in packages if arm in p.provides_arms), None)


def _module_found(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def check_description(packages: Sequence[Package], arm: str) -> Check:
    pkg = _find_arm(packages, arm)
    if pkg is None:
        return Check("static.description", "FAIL",
                     f"arm {arm!r} is not provided by any package (have: {[a for p in packages for a in p.provides_arms]})")
    try:
        desc = pkg.arm(arm)
    except (PackageError, DescriptionError, OSError) as exc:
        return Check("static.description", "FAIL", str(exc).replace("\n", " "))
    problems = []
    for chain in desc.chains:
        for name, q in chain.named_poses.items():
            if len(q) != len(chain.joints):
                problems.append(f"chain {chain.name}: pose {name!r} has {len(q)} values for {len(chain.joints)} joints")
                continue
            for j, v in zip(chain.joints, q):
                if not j.lower <= v <= j.upper:
                    problems.append(f"chain {chain.name}: pose {name!r}: joint {j.name} = {v} is outside "
                                    f"[{j.lower}, {j.upper}]")
    return _verdict("static.description", problems,
                    f"{desc.name} {desc.version[0]}.{desc.version[1]}, {len(desc.chains)} chain(s); requires satisfied, "
                    f"named poses inside the limits")


def check_adapters(packages: Sequence[Package], arm: str) -> Check:
    mine = [(p, a) for p in packages for a in p.adapters.values() if a.arm == arm]
    problems = []
    if not any(a.kind == "fake" for _, a in mine):
        problems.append(f"arm {arm!r} declares no adapter of kind fake (L1 runs against it)")
    for p, a in mine:
        where = f"adapter {a.name}"
        if a.kind != "read" and a.mode not in ("setpoint", "trajectory"):
            problems.append(f"{where}: mode {a.mode!r} is not setpoint or trajectory")
        if a.module is not None and not _module_found(a.module):
            problems.append(f"{where}: module {a.module} cannot be found")
        if a.path is not None and not a.path.is_file():
            problems.append(f"{where}: path {a.path} does not exist")
        if a.kind == "sim" and (a.model is None or not a.model.is_file()):
            build = f"; build it first: model_build = {a.model_build}" if a.model_build else \
                " (the adapter declares no model_build)"
            problems.append(f"{where}: model {a.model} does not exist{build}")
    return _verdict("static.adapters", problems,
                    f"{len(mine)} adapter(s) of {arm}: {', '.join(f'{a.name} ({a.kind})' for _, a in mine)}")


def check_apps(packages: Sequence[Package]) -> Check:
    problems, n = [], 0
    for p in packages:
        for a in p.apps.values():
            n += 1
            if a.path is not None and not a.path.is_file():
                problems.append(f"app {a.name}: path {a.path} does not exist")
            if a.module is not None and not _module_found(a.module):
                problems.append(f"app {a.name}: module {a.module} cannot be found")
            for u in a.uses:
                if u != "move_group":
                    problems.append(f"app {a.name}: uses {u!r} is not allowed")
            for vn, v in a.vars.items():
                if v.values is not None and v.default not in v.values:
                    problems.append(f"app {a.name}: vars.{vn}: default {v.default!r} is not in {list(v.values)}")
    return _verdict("static.apps", problems, f"{n} app(s)")


def _requests(packages: Sequence[Package], arm: str) -> List[Tuple[str, FlowRequest]]:
    """Every manifest flow preset, plus the arm's fake and sim adapters with an app of the package when no preset
    already renders that adapter plainly."""
    out: List[Tuple[str, FlowRequest]] = []
    for p in packages:
        for name in p.flows:
            out.append((name, request_from_preset(packages, name)))
    plain = {r.adapter for _, r in out if not r.fragments and r.backbone == "full"}
    for p in packages:
        apps = sorted(p.apps)
        for a in p.adapters.values():
            if a.arm == arm and a.kind in ("fake", "sim") and a.name not in plain and apps:
                same = next((r.app for _, r in out if r.adapter == a.name), apps[0])
                out.append((f"check_{a.name}", FlowRequest(adapter=a.name, app=same, name=f"check_{a.name}")))
    return out


def _dataflow_problems(df: Mapping) -> List[str]:
    nodes = df.get("nodes", [])
    problems, seen = [], set()
    for n in nodes:
        if n["id"] in seen:
            problems.append(f"node id {n['id']!r} appears twice")
        seen.add(n["id"])
    outputs = {n["id"]: n.get("outputs") for n in nodes}
    for consumer, key, sn, so in _edges(df):
        if sn not in outputs:
            problems.append(f"{consumer}/{key}: source node {sn!r} does not exist")
        elif so not in (outputs[sn] or []):
            problems.append(f"{consumer}/{key}: node {sn!r} declares no output {so!r}")
    return problems


def check_ports(flows: Mapping[str, Rendered]) -> Check:
    registry = {t.name.split("/", 1)[0]: t.deprecated for t in load_port_types()}
    problems, notes = [], []

    def check(flow: str, port: str, what: str) -> None:
        if port not in registry:
            problems.append(f"flow {flow}: {what} {port!r} is not in port_types.yaml")
        elif registry[port]:
            problems.append(f"flow {flow}: {what} {port!r} is deprecated in port_types.yaml ({registry[port]})")

    for name, r in flows.items():
        for consumer, key, sn, so in _edges(r.dataflow):
            if consumer in SKELETON or (consumer == "arm" and sn in SKELETON):
                check(name, key, f"{consumer} input")
            if sn in SKELETON or consumer in SKELETON:
                check(name, so, f"{sn} output")
        extra = r.record["adapter"]["name"]
        arm = next(n for n in r.dataflow["nodes"] if n["id"] == "arm")
        for out in arm.get("outputs") or []:
            if out not in ADAPTER_OUTPUTS and registry.get(out):
                notes.append(f"flow {name}: adapter {extra} output {out!r} is deprecated (not blocking)")
    problems = list(dict.fromkeys(problems))
    detail = f"{len(flows)} flow(s): every port the core backbone connects is registered and current"
    return _verdict("static.ports", problems, detail + ("; " + "; ".join(dict.fromkeys(notes)) if notes else ""))


def core_untouched(before: CoreSnapshot, after: CoreSnapshot) -> Check:
    """``static.core_untouched`` from two snapshots of the core checkout."""
    changed = before.diff(after)
    mode = "git status" if before.git is not None else "file modification times"
    return (Check("static.core_untouched", "FAIL", "the core checkout changed during the checks: "
                  + "; ".join(changed[:10]))
            if changed else Check("static.core_untouched", "PASS", f"{before.root} unchanged ({mode})"))


def run_static_detailed(paths: Sequence[Path], arm: str, workspace: Path, core_root: Path,
                        overrides: Optional[Mapping[str, float]] = None,
                        core_check: bool = True) -> Tuple[List[Check], Dict[str, str]]:
    """The checks and ``{flow: render id}`` of the flows rendered. ``core_check=False``: no
    ``static.core_untouched`` (the caller snapshots the core around a longer run, as ``run.py`` does for L1/L2)."""
    before = CoreSnapshot(core_root)
    checks: List[Check] = []
    renders: Dict[str, str] = {}
    rest = ["static.description", "static.adapters", "static.apps", "static.render", "static.safety_wiring",
            "static.ports", "static.safety_env"]
    packages: List[Package] = []
    problems = []
    for path in paths:
        try:
            packages.append(load_package(Path(path)))
        except (PackageError, OSError) as exc:
            problems.append(str(exc).replace("\n", " "))
    if problems:
        checks.append(Check("static.manifest", "FAIL", "; ".join(problems)))
        checks += _skip(rest, "the manifest did not load")
    else:
        checks.append(Check("static.manifest", "PASS", ", ".join(
            f"{p.name} (manifest {p.manifest_version[0]}.{p.manifest_version[1]}, requires satisfied)"
            for p in packages)))
        checks += [check_description(packages, arm), check_adapters(packages, arm), check_apps(packages)]
        tolerances = {k: v for k, v in (overrides or {}).items() if k in TOLERANCE_ENV}
        flows: Dict[str, Rendered] = {}
        errors = []
        requests = _requests(packages, arm)
        for name, req in requests:
            try:
                r = render_flow(packages, req, Path(workspace), sys.executable, tolerances)
            except (RenderError, PackageError, DescriptionError, OSError) as exc:
                errors.append(f"flow {name}: {str(exc)}".replace("\n", " "))
                continue
            bad = _dataflow_problems(r.dataflow)
            if bad:
                errors.append(f"flow {name}: not a valid dataflow: " + "; ".join(bad))
                continue
            flows[name] = r
            renders[name] = r.render_id
        checks.append(_verdict("static.render", errors, f"{len(flows)} flow(s) rendered in memory and valid: "
                                                         f"{', '.join(flows)}"))
        if not flows:
            checks += _skip(["static.safety_wiring", "static.ports", "static.safety_env"], "no flow rendered")
        else:
            wiring = [f"flow {n}: {p}" for n, r in flows.items() for p in check_safety_wiring(r.dataflow)]
            checks.append(_verdict("static.safety_wiring", wiring, f"{len(flows)} flow(s): the arm's commands come "
                                                                    f"only from arm_gate"))
            checks.append(check_ports(flows))
            env, pinned_n = [], 0
            for n, r in flows.items():
                pinned = r.record["adapter"]["pinned"]
                pinned_n += len(pinned)
                env += [f"flow {n}: {p}" for p in check_safety_env(r.dataflow, pinned)]
            checks.append(_verdict("static.safety_env", env, f"{pinned_n} pinned variable(s) written with a value "
                                                              f"in {len(flows)} flow(s)"))
    if core_check:
        checks.append(core_untouched(before, CoreSnapshot(core_root)))
    order = ["static.manifest", "static.description", "static.adapters", "static.apps", "static.render",
             "static.safety_wiring", "static.ports", "static.safety_env", "static.core_untouched"]
    checks.sort(key=lambda c: order.index(c.id))
    return checks, renders


def run_static(packages: Sequence[Path], arm: str, workspace: Path, core_root: Path,
               overrides: Optional[Mapping[str, float]] = None) -> List[Check]:
    return run_static_detailed(packages, arm, workspace, core_root, overrides)[0]
