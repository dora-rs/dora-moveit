"""Package manifest 1.0: ``dora_moveit_package.yaml`` at the root of a robot package (docs/INTEGRATION.md).

Same shape as Dora Nav's ``dora_nav_package.yaml``; a robot package may carry both. ``requires`` is checked against
``contracts/versions.yaml`` before any other file of the package is read; ``verified`` is a record of accepted
combinations and is not used for the check.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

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

# Field paths of the manifest; its fingerprint is in contracts/versions.yaml.
PACKAGE_MANIFEST_FIELDS: Tuple[str, ...] = (
    "manifest_version",
    "package",
    "requires",
    "verified",
    "provides",
    "provides.arms",
)

_TOP_REQUIRED = ("manifest_version", "package", "requires", "provides")
_TOP_OPTIONAL = ("verified",)
_PROVIDES_KEYS = ("arms",)


class PackageError(ValueError):
    """A package manifest is malformed or the package needs interface versions this dora-moveit does not have."""


@dataclass(frozen=True)
class Package:
    root: Path
    name: str
    manifest_version: Tuple[int, int]
    requires: Dict[str, str]
    provides_arms: Dict[str, Path]
    verified: List[Dict[str, Any]] = field(default_factory=list, hash=False)

    def arm(self, name: str) -> ArmDescription:
        if name not in self.provides_arms:
            raise PackageError(f"{self.root / MANIFEST_FILE}: provides no arm {name!r} (has {sorted(self.provides_arms)})")
        return load_arm_description(self.provides_arms[name])


def _fail(source: Path, msg: str):
    raise PackageError(f"{source}: {msg}")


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

    return Package(root=root, name=name, manifest_version=have, requires=dict(requires),
                   provides_arms=arms, verified=list(verified))
