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
from dora_moveit.render.render import (
    ADAPTER_OUTPUTS,
    TOLERANCE_ENV,
    FlowRequest,
    Rendered,
    RenderError,
    render_flow,
    request_from_preset,
)
from dora_moveit.render.wiring import SKELETON, check_safety_wiring, dataflow_problems, edges

from dora_moveit.conformance.arm_check.report import Check
from dora_moveit.identity import core_identity, core_package_dirs

# The wiring checks (check_safety_wiring, dataflow_problems) are the renderer's: render_flow refuses a flow that fails
# them, and L0 runs them again on every flow it renders.


# ------------------------------------------------------------------------------------------------ env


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
    """The core as it is now. A source checkout: ``git status --porcelain --untracked-files=all`` (ignored files do
    not count), or, when it is not a git checkout, the modification times of its files outside ``__pycache__``.
    An installed core (``of_core()`` without a checkout): the modification times of the files of the installed
    packages, never git (the environment may sit inside some other repository)."""

    def __init__(self, root: Optional[Path] = None, package_dirs: Optional[Sequence[Path]] = None):
        self.package_dirs = [Path(d) for d in package_dirs] if package_dirs is not None else None
        self.root = Path(root) if root is not None else (self.package_dirs[0] if self.package_dirs else Path("."))
        self.git = None if self.package_dirs is not None else _git_status(self.root)
        self.files = self._scan() if self.git is None else None

    @classmethod
    def of_core(cls) -> "CoreSnapshot":
        """The core running now: its checkout when it is one, else its installed package directories."""
        path = core_identity()["path"]
        if path is not None:
            return cls(Path(path))
        return cls(package_dirs=core_package_dirs())

    @property
    def label(self) -> str:
        return ", ".join(str(d) for d in self.package_dirs) if self.package_dirs is not None else str(self.root)

    def _scan(self) -> Dict[str, Tuple[int, int]]:
        if self.package_dirs is None:
            return _mtimes(self.root)
        snap: Dict[str, Tuple[int, int]] = {}
        for d in self.package_dirs:
            snap.update({f"{d.name}/{k}": v for k, v in _mtimes(d).items()})
        return snap

    def diff(self, after: "CoreSnapshot") -> List[str]:
        if self.git is not None and after.git is not None:
            before, now = set(self.git.splitlines()), set(after.git.splitlines())
            return sorted(f"git status: {line}" for line in (before ^ now))
        a = self.files if self.files is not None else self._scan()
        b = after.files if after.files is not None else self._scan()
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


def _why_no_flow(packages: Sequence[Package], arm: str) -> str:
    if not any(p.apps for p in packages):
        return ("the package declares no app" if len(packages) == 1 else "none of the packages declares an app") + \
            " (a flow is an adapter and an app: manifest 1.1 provides.apps)"
    return (f"no flow preset, and arm {arm!r} has no fake or sim adapter to render with an app "
            f"(manifest 1.1 provides.flows / provides.adapters)")


def check_adapter_pins(packages: Sequence[Package], arm: str,
                       flows: Mapping[str, Rendered]) -> Tuple[List[str], List[str]]:
    """``(problems, notes)`` on what the hardware adapters pin: every adapter of the arm and every adapter a rendered
    flow uses. A ``read`` adapter that pins nothing is a problem (its enable variable(s) must be written, so an
    exported enable cannot power the arm in a read-only flow); a ``real`` one that pins nothing is a note."""
    used = {r.record["adapter"]["name"] for r in flows.values()}
    adapters = {a.name: a for p in packages for a in p.adapters.values() if a.arm == arm or a.name in used}
    problems, notes = [], []
    for name in sorted(adapters):
        a = adapters[name]
        if a.pinned:
            continue
        if a.kind == "read":
            problems.append(f"adapter {name} (kind read) pins no variable: a read adapter must pin its enable "
                            f"variable(s)")
        elif a.kind == "real":
            notes.append(f"adapter {name} (kind real) pins no variable; a variable the shell exports (enable, bus) "
                         f"reaches it unless the manifest writes and pins it")
    return problems, notes


def check_ports(flows: Mapping[str, Rendered]) -> Check:
    registry = {t.name.split("/", 1)[0]: t.deprecated for t in load_port_types()}
    problems, notes = [], []

    def check(flow: str, port: str, what: str) -> None:
        if port not in registry:
            problems.append(f"flow {flow}: {what} {port!r} is not in port_types.yaml")
        elif registry[port]:
            problems.append(f"flow {flow}: {what} {port!r} is deprecated in port_types.yaml ({registry[port]})")

    for name, r in flows.items():
        for consumer, key, sn, so in edges(r.dataflow):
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
    """``static.core_untouched`` from two snapshots of the core (checkout or installed packages)."""
    changed = before.diff(after)
    mode = "git status" if before.git is not None else "file modification times"
    return (Check("static.core_untouched", "FAIL", "the core checkout changed during the checks: "
                  + "; ".join(changed[:10]))
            if changed else Check("static.core_untouched", "PASS", f"{before.label} unchanged ({mode})"))


def run_static_detailed(paths: Sequence[Path], arm: str, workspace: Path, core_root: Optional[Path],
                        overrides: Optional[Mapping[str, float]] = None,
                        core_check: bool = True) -> Tuple[List[Check], Dict[str, str]]:
    """The checks and ``{flow: render id}`` of the flows rendered. ``core_root`` None: the core running now (``CoreSnapshot.of_core``). ``core_check=False``: no
    ``static.core_untouched`` (the caller snapshots the core around a longer run, as ``cli.py`` does for L1/L2)."""
    snapshot = (lambda: CoreSnapshot(core_root)) if core_root is not None else CoreSnapshot.of_core
    before = snapshot()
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
            bad = dataflow_problems(r.dataflow)
            if bad:
                errors.append(f"flow {name}: not a valid dataflow: " + "; ".join(bad))
                continue
            flows[name] = r
            renders[name] = r.render_id
        if not flows and not errors:
            errors.append("no flow could be rendered: " + _why_no_flow(packages, arm))
        checks.append(_verdict("static.render", errors, f"{len(flows)} flow(s) rendered in memory and valid: "
                                                         f"{', '.join(flows)}"))
        if not flows:
            checks += _skip(["static.safety_wiring", "static.ports", "static.safety_env"], "no flow rendered")
        else:
            wiring = [f"flow {n}: {p}" for n, r in flows.items() for p in check_safety_wiring(r.dataflow)]
            checks.append(_verdict("static.safety_wiring", wiring, f"{len(flows)} flow(s): the arm's commands come "
                                                                    f"only from arm_gate"))
            checks.append(check_ports(flows))
            env, notes = check_adapter_pins(packages, arm, flows)
            pinned_n = 0
            for n, r in flows.items():
                pinned = r.record["adapter"]["pinned"]
                pinned_n += len(pinned)
                env += [f"flow {n}: {p}" for p in check_safety_env(r.dataflow, pinned)]
            checks.append(_verdict("static.safety_env", env, f"{pinned_n} pinned variable(s) written with a value "
                                                              f"in {len(flows)} flow(s)"
                                   + "".join(f"; note: {x}" for x in notes)))
    if core_check:
        checks.append(core_untouched(before, snapshot()))
    order = ["static.manifest", "static.description", "static.adapters", "static.apps", "static.render",
             "static.safety_wiring", "static.ports", "static.safety_env", "static.core_untouched"]
    checks.sort(key=lambda c: order.index(c.id))
    return checks, renders


def run_static(packages: Sequence[Path], arm: str, workspace: Path, core_root: Optional[Path],
               overrides: Optional[Mapping[str, float]] = None) -> List[Check]:
    return run_static_detailed(packages, arm, workspace, core_root, overrides)[0]
