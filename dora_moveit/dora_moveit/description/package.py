"""Package manifest 1.1: ``dora_moveit_package.yaml`` at the root of a robot package (docs/INTEGRATION.md).

Same shape as Dora Nav's ``dora_nav_package.yaml``; a robot package may carry both. 1.1 adds the optional
``provides.adapters``, ``apps``, ``fragments`` and ``flows`` (the inputs of the dataflow renderer); a 1.0 manifest
loads as before. ``requires`` is checked against
``dora_moveit/contracts/versions.yaml`` before any other file of the package is read; ``verified`` is a record of accepted
combinations and is not used for the check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from dora_moveit.arm_api import ARM_COMMAND_PACKAGE
from dora_moveit.conformance import REF_ARM_PACKAGE
from dora_moveit.controller.messages import EE_KINDS, ContractDefaults
from dora_moveit.description.arm import ArmDescription, load_arm_description
from dora_moveit.description.versions import (
    InterfaceVersion,
    VersionError,
    check_requires,
    format_version,
    load_versions,
    parse_version,
)

MANIFEST_FILE = "dora_moveit_package.yaml"

# Field paths of the manifest; its fingerprint is in dora_moveit/contracts/versions.yaml.
PACKAGE_MANIFEST_FIELDS: Tuple[str, ...] = (
    "manifest_version",
    "package",
    "requires",
    "verified",
    "provides",
    "provides.arms",
    "provides.adapters",
    "provides.adapters.arm",
    "provides.adapters.kind",
    "provides.adapters.mode",
    "provides.adapters.path",
    "provides.adapters.module",
    "provides.adapters.args",
    "provides.adapters.env",
    "provides.adapters.inputs",
    "provides.adapters.outputs",
    "provides.adapters.tolerances",
    "provides.adapters.model",
    "provides.adapters.model_build",
    "provides.adapters.pinned",
    "provides.adapters.end_effector",
    "provides.adapters.end_effector.kind",
    "provides.apps",
    "provides.apps.path",
    "provides.apps.module",
    "provides.apps.args",
    "provides.apps.env",
    "provides.apps.uses",
    "provides.apps.vars",
    "provides.apps.vars.default",
    "provides.apps.vars.values",
    "provides.apps.inputs",
    "provides.fragments",
    "provides.flows",
    "provides.flows.adapter",
    "provides.flows.app",
    "provides.flows.fragments",
    "provides.flows.set",
    "provides.flows.planner",
    "provides.flows.backbone",
)

_TOP_REQUIRED = ("manifest_version", "package", "requires", "provides")
_TOP_OPTIONAL = ("verified",)
_PROVIDES_KEYS = ("arms", "adapters", "apps", "fragments", "flows")
_ADAPTER_KEYS = ("arm", "kind", "mode", "path", "module", "args", "env", "inputs", "outputs", "tolerances", "model",
                 "model_build", "pinned", "end_effector")
_APP_KEYS = ("path", "module", "args", "env", "uses", "vars", "inputs")
_FLOW_KEYS = ("adapter", "app", "fragments", "set", "planner", "backbone")
_KINDS = ("real", "fake", "sim", "read")
_MODES = ("setpoint", "trajectory")
_USES = ("move_group",)
_PLANNERS = ("simple", "ompl")
_BACKBONES = ("full", "none")
_TOLERANCE_KEYS = tuple(ContractDefaults.__dataclass_fields__)


class PackageError(ValueError):
    """A package manifest is malformed or the package needs interface versions this dora-moveit does not have."""


# Packages that ship with the core, named on a command line as ``builtin:<name>``.
BUILTIN_PACKAGES: Dict[str, Path] = {"arm_command": ARM_COMMAND_PACKAGE, "ref_arm": REF_ARM_PACKAGE}
_BUILTIN_PREFIX = "builtin:"


def resolve_package_arg(text: str) -> Path:
    """A ``--package`` value: ``builtin:<name>`` is a package shipped with the core, anything else a path."""
    if text.startswith(_BUILTIN_PREFIX):
        name = text[len(_BUILTIN_PREFIX):]
        if name not in BUILTIN_PACKAGES:
            raise PackageError(f"unknown builtin package {name!r}; known: {', '.join(sorted(BUILTIN_PACKAGES))}")
        return BUILTIN_PACKAGES[name]
    return Path(text)


@dataclass(frozen=True)
class Adapter:
    name: str
    arm: str
    kind: str
    mode: Optional[str]
    path: Optional[Path]
    module: Optional[str]
    args: str = ""
    env: Dict[str, str] = field(default_factory=dict, hash=False)
    inputs: Dict[str, str] = field(default_factory=dict, hash=False)
    outputs: Tuple[str, ...] = ()
    tolerances: Dict[str, float] = field(default_factory=dict, hash=False)
    model: Optional[Path] = None
    model_build: Optional[str] = None
    pinned: Tuple[str, ...] = ()
    end_effector: Optional[str] = None  # "gripper" when the adapter declares one (manifest 1.2)


@dataclass(frozen=True)
class AppVar:
    default: str
    values: Optional[Tuple[str, ...]] = None


@dataclass(frozen=True)
class App:
    name: str
    path: Optional[Path]
    module: Optional[str]
    args: str = ""
    env: Dict[str, str] = field(default_factory=dict, hash=False)
    uses: Tuple[str, ...] = ()
    vars: Dict[str, AppVar] = field(default_factory=dict, hash=False)
    inputs: Dict[str, str] = field(default_factory=dict, hash=False)


@dataclass(frozen=True)
class FlowPreset:
    name: str
    adapter: str
    app: str
    fragments: Tuple[str, ...] = ()
    set: Dict[str, str] = field(default_factory=dict, hash=False)
    planner: str = "simple"
    backbone: str = "full"


@dataclass(frozen=True)
class Package:
    root: Path
    name: str
    manifest_version: Tuple[int, int]
    requires: Dict[str, str]
    provides_arms: Dict[str, Path]
    verified: List[Dict[str, Any]] = field(default_factory=list, hash=False)
    adapters: Dict[str, Adapter] = field(default_factory=dict, hash=False)
    apps: Dict[str, App] = field(default_factory=dict, hash=False)
    fragments: Dict[str, Path] = field(default_factory=dict, hash=False)
    flows: Dict[str, FlowPreset] = field(default_factory=dict, hash=False)

    def arm(self, name: str) -> ArmDescription:
        if name not in self.provides_arms:
            raise PackageError(f"{self.root / MANIFEST_FILE}: provides no arm {name!r} (has {sorted(self.provides_arms)})")
        return load_arm_description(self.provides_arms[name])


def _fail(source: Path, msg: str):
    raise PackageError(f"{source}: {msg}")


def _mapping(source: Path, where: str, value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        _fail(source, f"{where}: expected a mapping")
    return value


def _entry(source: Path, where: str, value: Any, keys: Tuple[str, ...]) -> Dict[str, Any]:
    if not isinstance(value, dict):
        _fail(source, f"{where}: expected a mapping")
    for key in value:
        if key not in keys:
            _fail(source, f"{where}.{key}: unknown key")
    return value


def _str(source: Path, where: str, value: Any, default: Optional[str] = None) -> str:
    if value is None and default is not None:
        return default
    if not isinstance(value, str):
        _fail(source, f"{where}: expected a string, got {value!r}")
    return value


def _str_map(source: Path, where: str, value: Any) -> Dict[str, str]:
    value = _mapping(source, where, value)
    for k, v in value.items():
        if not isinstance(v, str):
            _fail(source, f"{where}.{k}: expected a string, got {v!r}")
    return {str(k): v for k, v in value.items()}


def _str_list(source: Path, where: str, value: Any) -> Tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        _fail(source, f"{where}: expected a list of strings")
    return tuple(value)


def _rel_path(source: Path, root: Path, where: str, rel: Any, must_exist: bool = True) -> Path:
    if not isinstance(rel, str) or not rel:
        _fail(source, f"{where}: expected a path relative to the package root, got {rel!r}")
    target = (root / rel).resolve()
    if not target.is_relative_to(root):
        _fail(source, f"{where}: {rel} is outside the package")
    if must_exist and not target.is_file():
        _fail(source, f"{where}: {rel} does not exist")
    return target


def _path_or_module(source: Path, root: Path, where: str, raw: Dict[str, Any]) -> Tuple[Optional[Path], Optional[str]]:
    has_path, has_module = raw.get("path") is not None, raw.get("module") is not None
    if has_path and has_module:
        _fail(source, f"{where}: both path and module are set, give one")
    if not has_path and not has_module:
        _fail(source, f"{where}: needs path or module")
    if has_module:
        return None, _str(source, f"{where}.module", raw["module"])
    return _rel_path(source, root, f"{where}.path", raw["path"]), None


def _parse_end_effector(source: Path, where: str, raw: Any, kind: str, manifest: Tuple[int, int]) -> str:
    where = f"{where}.end_effector"
    if manifest < (1, 2):
        _fail(source, f"{where}: needs manifest_version 1.2 (this manifest is {format_version(manifest)})")
    if kind == "read":
        _fail(source, f"{where}: not allowed when kind is read")
    ee = _entry(source, where, raw, ("kind",))
    ee_kind = ee.get("kind")
    if ee_kind not in EE_KINDS:
        _fail(source, f"{where}.kind: {ee_kind!r}, expected one of {list(EE_KINDS)}")
    return ee_kind


def _parse_adapters(source: Path, root: Path, raw: Any, arms: Dict[str, Path],
                    manifest: Tuple[int, int]) -> Dict[str, Adapter]:
    out: Dict[str, Adapter] = {}
    for name, a in _mapping(source, "provides.adapters", raw).items():
        where = f"provides.adapters.{name}"
        a = _entry(source, where, a, _ADAPTER_KEYS)
        arm = _str(source, f"{where}.arm", a.get("arm"))
        if arm not in arms:
            _fail(source, f"{where}.arm: {arm!r} is not in provides.arms (has {sorted(arms)})")
        kind = a.get("kind")
        if kind not in _KINDS:
            _fail(source, f"{where}.kind: {kind!r}, expected one of {list(_KINDS)}")
        mode = a.get("mode")
        if kind == "read":
            if mode is not None:
                _fail(source, f"{where}.mode: not allowed when kind is read")
        elif mode not in _MODES:
            _fail(source, f"{where}.mode: {mode!r}, expected one of {list(_MODES)}")
        path, module = _path_or_module(source, root, where, a)
        model = None
        if kind == "sim":
            if a.get("model") is None:
                _fail(source, f"{where}.model: required when kind is sim")
            # May be absent at load time: the conformance check L0 reports a missing model with model_build.
            model = _rel_path(source, root, f"{where}.model", a["model"], must_exist=False)
        elif a.get("model") is not None:
            model = _rel_path(source, root, f"{where}.model", a["model"], must_exist=False)
        tol = _mapping(source, f"{where}.tolerances", a.get("tolerances"))
        for key, val in tol.items():
            if key not in _TOLERANCE_KEYS:
                _fail(source, f"{where}.tolerances.{key}: not a contract default (has {list(_TOLERANCE_KEYS)})")
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                _fail(source, f"{where}.tolerances.{key}: expected a positive finite number, got {val!r}")
        build = a.get("model_build")
        end_effector = (_parse_end_effector(source, where, a["end_effector"], kind, manifest)
                        if "end_effector" in a else None)
        out[str(name)] = Adapter(
            name=str(name), arm=arm, kind=kind, mode=mode, path=path, module=module,
            args=_str(source, f"{where}.args", a.get("args"), ""),
            env=_str_map(source, f"{where}.env", a.get("env")),
            inputs=_str_map(source, f"{where}.inputs", a.get("inputs")),
            outputs=_str_list(source, f"{where}.outputs", a.get("outputs")),
            tolerances={str(k): float(v) for k, v in tol.items()},
            model=model, model_build=None if build is None else _str(source, f"{where}.model_build", build),
            pinned=_str_list(source, f"{where}.pinned", a.get("pinned")), end_effector=end_effector)
    return out


def _parse_apps(source: Path, root: Path, raw: Any) -> Dict[str, App]:
    out: Dict[str, App] = {}
    for name, a in _mapping(source, "provides.apps", raw).items():
        where = f"provides.apps.{name}"
        a = _entry(source, where, a, _APP_KEYS)
        path, module = _path_or_module(source, root, where, a)
        uses = _str_list(source, f"{where}.uses", a.get("uses"))
        for u in uses:
            if u not in _USES:
                _fail(source, f"{where}.uses: {u!r}, expected only {list(_USES)}")
        variables: Dict[str, AppVar] = {}
        for vname, v in _mapping(source, f"{where}.vars", a.get("vars")).items():
            vwhere = f"{where}.vars.{vname}"
            v = _entry(source, vwhere, v, ("default", "values"))
            default = _str(source, f"{vwhere}.default", v.get("default"))
            values = None if v.get("values") is None else _str_list(source, f"{vwhere}.values", v["values"])
            if values is not None and default not in values:
                _fail(source, f"{vwhere}.default: {default!r} is not in values {list(values)}")
            variables[str(vname)] = AppVar(default=default, values=values)
        out[str(name)] = App(
            name=str(name), path=path, module=module, args=_str(source, f"{where}.args", a.get("args"), ""),
            env=_str_map(source, f"{where}.env", a.get("env")), uses=uses, vars=variables,
            inputs=_str_map(source, f"{where}.inputs", a.get("inputs")))
    return out


def _parse_fragments(source: Path, root: Path, raw: Any) -> Dict[str, Path]:
    return {str(n): _rel_path(source, root, f"provides.fragments.{n}", rel)
            for n, rel in _mapping(source, "provides.fragments", raw).items()}


def _parse_flows(source: Path, raw: Any, adapters: Dict[str, Adapter], apps: Dict[str, App],
                 fragments: Dict[str, Path]) -> Dict[str, FlowPreset]:
    out: Dict[str, FlowPreset] = {}
    for name, f in _mapping(source, "provides.flows", raw).items():
        where = f"provides.flows.{name}"
        f = _entry(source, where, f, _FLOW_KEYS)
        adapter = _str(source, f"{where}.adapter", f.get("adapter"))
        if adapter not in adapters:
            _fail(source, f"{where}.adapter: {adapter!r} is not in provides.adapters (has {sorted(adapters)})")
        app = _str(source, f"{where}.app", f.get("app"))
        if app not in apps:
            _fail(source, f"{where}.app: {app!r} is not in provides.apps (has {sorted(apps)})")
        frags = _str_list(source, f"{where}.fragments", f.get("fragments"))
        for fr in frags:
            if fr not in fragments:
                _fail(source, f"{where}.fragments: {fr!r} is not in provides.fragments (has {sorted(fragments)})")
        planner = _str(source, f"{where}.planner", f.get("planner"), "simple")
        if planner not in _PLANNERS:
            _fail(source, f"{where}.planner: {planner!r}, expected one of {list(_PLANNERS)}")
        backbone = _str(source, f"{where}.backbone", f.get("backbone"), "full")
        if backbone not in _BACKBONES:
            _fail(source, f"{where}.backbone: {backbone!r}, expected one of {list(_BACKBONES)}")
        if backbone == "none" and adapters[adapter].kind != "read":
            _fail(source, f"{where}.backbone: backbone none needs an adapter of kind read, "
                          f"{adapter!r} is {adapters[adapter].kind}")
        sets = _str_map(source, f"{where}.set", f.get("set"))
        for key, val in sets.items():
            var = apps[app].vars.get(key)
            if var is None:
                _fail(source, f"{where}.set.{key}: {key} is not declared in provides.apps.{app}.vars "
                              f"(has {sorted(apps[app].vars)})")
            if var.values is not None and val not in var.values:
                _fail(source, f"{where}.set.{key}: {val!r} is not one of {list(var.values)}")
        out[str(name)] = FlowPreset(name=str(name), adapter=adapter, app=app, fragments=frags, set=sets,
                                    planner=planner, backbone=backbone)
    return out


def load_package(path: Path, versions: Optional[Dict[str, InterfaceVersion]] = None) -> Package:
    """Read a package's manifest, check it and its ``requires``; only then resolve the files it provides."""
    root = Path(path).resolve()
    source = root / MANIFEST_FILE
    if not source.is_file():
        raise PackageError(f"{root}: no {MANIFEST_FILE}")
    try:
        data = yaml.safe_load(source.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PackageError(f"{source}: not valid YAML: {exc}") from None
    if not isinstance(data, dict):
        _fail(source, "expected a mapping")

    # Versions first: a manifest for a newer dora-moveit gets the version error, not an unknown-key error.
    versions = versions if versions is not None else load_versions()
    core = versions["package_manifest"].version
    if "manifest_version" not in data:
        _fail(source, "manifest_version: missing")
    try:
        have = parse_version(data["manifest_version"])
    except VersionError as exc:
        raise PackageError(f"{source}: manifest_version: {exc}") from None
    if have[0] != core[0] or have[1] > core[1]:
        _fail(source, f"manifest {format_version(have)}, this dora-moveit reads manifest {format_version(core)}")

    if "requires" not in data:
        _fail(source, "requires: missing")
    requires = data["requires"]
    if not isinstance(requires, dict) or not all(isinstance(v, str) for v in requires.values()):
        _fail(source, "requires: expected a mapping of interface name to version range")
    errors = check_requires(requires, versions)
    if errors:
        _fail(source, "; ".join(errors))

    for key in data:
        if key not in _TOP_REQUIRED and key not in _TOP_OPTIONAL:
            _fail(source, f"{key}: unknown key")
    for key in _TOP_REQUIRED:
        if key not in data:
            _fail(source, f"{key}: missing")

    # From here on the package's own files may be read.
    name = data["package"]
    if not isinstance(name, str) or not name:
        _fail(source, f"package: expected a non-empty string, got {name!r}")
    verified = data.get("verified") or []
    if not isinstance(verified, list):
        _fail(source, "verified: expected a list")
    provides = data["provides"]
    if not isinstance(provides, dict):
        _fail(source, "provides: expected a mapping")
    for key in provides:
        if key not in _PROVIDES_KEYS:
            _fail(source, f"provides.{key}: unknown key")
    arms_raw = provides.get("arms") or {}
    if not isinstance(arms_raw, dict):
        _fail(source, "provides.arms: expected a mapping of arm name to file")
    arms: Dict[str, Path] = {}
    for arm_name, rel in arms_raw.items():
        target = (root / str(rel)).resolve()
        if not target.is_relative_to(root):
            _fail(source, f"provides.arms.{arm_name}: {rel} is outside the package")
        if not target.is_file():
            _fail(source, f"provides.arms.{arm_name}: {rel} does not exist")
        arms[str(arm_name)] = target

    adapters = _parse_adapters(source, root, provides.get("adapters"), arms, have)
    apps = _parse_apps(source, root, provides.get("apps"))
    fragments = _parse_fragments(source, root, provides.get("fragments"))
    flows = _parse_flows(source, provides.get("flows"), adapters, apps, fragments)

    return Package(root=root, name=name, manifest_version=have, requires=dict(requires),
                   provides_arms=arms, verified=list(verified), adapters=adapters, apps=apps,
                   fragments=fragments, flows=flows)
