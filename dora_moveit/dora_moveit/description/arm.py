"""Arm description 1.0: the physical quantities of an arm as data (docs/ARM_DESCRIPTION.md).

Units: metres, radians, rad/s, rad/s^2, N*m. Unknown keys are errors (with the key's path), never ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from dora_moveit.description.versions import VersionError, format_version, load_versions, parse_version

FORMAT = "arm_description"
JOINT_TYPES = ("revolute",)  # the core models every joint as revolute
MOUNT_PARENTS = ("world",)
SHAPES = ("sphere",)

# Field paths of the format; its fingerprint is in dora_moveit/contracts/versions.yaml.
ARM_DESCRIPTION_FIELDS: Tuple[str, ...] = (
    "format",
    "version",
    "name",
    "collision_margin",
    "chains",
    "chains.*.mount",
    "chains.*.mount.parent",
    "chains.*.mount.xyz",
    "chains.*.mount.rpy",
    "chains.*.joints",
    "chains.*.joints[].name",
    "chains.*.joints[].type",
    "chains.*.joints[].lower",
    "chains.*.joints[].upper",
    "chains.*.joints[].velocity",
    "chains.*.joints[].effort",
    "chains.*.joints[].acceleration",
    "chains.*.joints[].axis",
    "chains.*.joints[].origin",
    "chains.*.joints[].origin.xyz",
    "chains.*.joints[].origin.rpy",
    "chains.*.collision",
    "chains.*.collision[].link",
    "chains.*.collision[].shape",
    "chains.*.collision[].size",
    "chains.*.tool",
    "chains.*.tool.xyz",
    "chains.*.named_poses",
)

Vec3 = Tuple[float, float, float]


class DescriptionError(ValueError):
    """An arm description does not follow the format; the message names the file and the key's path."""


@dataclass(frozen=True)
class Joint:
    name: str
    type: str
    lower: float
    upper: float
    velocity: float
    effort: Optional[float]
    acceleration: Optional[float]
    origin_xyz: Vec3
    origin_rpy: Vec3
    axis: Optional[Vec3] = None  # None: the joint turns about (slides along) its local Z


@dataclass(frozen=True)
class Collision:
    link: str
    shape: str
    size: Tuple[float, ...]


@dataclass(frozen=True)
class Chain:
    name: str
    mount_parent: str
    mount_xyz: Vec3
    mount_rpy: Vec3
    joints: Tuple[Joint, ...]
    collision: Tuple[Collision, ...]
    tool_xyz: Optional[Vec3]
    named_poses: Dict[str, Tuple[float, ...]] = field(hash=False)


@dataclass(frozen=True)
class ArmDescription:
    version: Tuple[int, int]
    name: str
    collision_margin: float
    chains: Tuple[Chain, ...]


class _Reader:
    """Strict access to nested YAML data with the key path in every error."""

    def __init__(self, source: str):
        self.source = source

    def fail(self, path: str, msg: str):
        raise DescriptionError(f"{self.source}: {path}: {msg}")

    def mapping(self, value: Any, path: str, required: Tuple[str, ...], optional: Tuple[str, ...] = ()):
        if not isinstance(value, dict):
            self.fail(path, "expected a mapping")
        for key in value:
            if key not in required and key not in optional:
                self.fail(f"{path}.{key}" if path else str(key), "unknown key")
        for key in required:
            if key not in value:
                self.fail(f"{path}.{key}" if path else key, "missing")
        return value

    def number(self, value: Any, path: str, positive: bool = False) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            self.fail(path, f"expected a number, got {value!r}")
        if positive and not value > 0:
            self.fail(path, f"must be > 0, got {value!r}")
        return float(value)

    def vector(self, value: Any, path: str, length: int) -> Tuple[float, ...]:
        if not isinstance(value, list) or len(value) != length:
            self.fail(path, f"expected a list of {length} numbers, got {value!r}")
        return tuple(self.number(v, f"{path}[{i}]") for i, v in enumerate(value))

    def text(self, value: Any, path: str) -> str:
        if not isinstance(value, str) or not value:
            self.fail(path, f"expected a non-empty string, got {value!r}")
        return value


def _check_version(r: _Reader, text: Any) -> Tuple[int, int]:
    try:
        have = parse_version(text)
    except VersionError as exc:
        raise VersionError(f"{r.source}: version: {exc}") from None
    core = load_versions()["arm_description"].version
    if have[0] != core[0] or have[1] > core[1]:
        raise VersionError(
            f"{r.source}: arm description {format_version(have)}, "
            f"this dora-moveit reads arm description {format_version(core)}"
        )
    return have


def _joint(r: _Reader, raw: Any, path: str) -> Joint:
    m = r.mapping(raw, path, ("name", "type", "lower", "upper", "velocity", "origin"), ("effort", "acceleration", "axis"))
    name = r.text(m["name"], f"{path}.name")
    if m["type"] not in JOINT_TYPES:
        r.fail(f"{path}.type", f"joint {name}: type must be one of {JOINT_TYPES}, got {m['type']!r}")
    lower, upper = r.number(m["lower"], f"{path}.lower"), r.number(m["upper"], f"{path}.upper")
    if lower > upper:
        r.fail(path, f"joint {name}: lower {lower} is above upper {upper}")
    origin = r.mapping(m["origin"], f"{path}.origin", ("xyz", "rpy"))
    axis = None
    if "axis" in m:
        axis = r.vector(m["axis"], f"{path}.axis", 3)
        if not any(axis):
            r.fail(f"{path}.axis", f"joint {name}: axis must not be the zero vector")
    return Joint(
        name=name,
        type=m["type"],
        lower=lower,
        upper=upper,
        velocity=r.number(m["velocity"], f"{path}.velocity", positive=True),
        effort=r.number(m["effort"], f"{path}.effort", positive=True) if "effort" in m else None,
        acceleration=(
            r.number(m["acceleration"], f"{path}.acceleration", positive=True) if "acceleration" in m else None
        ),
        origin_xyz=r.vector(origin["xyz"], f"{path}.origin.xyz", 3),
        origin_rpy=r.vector(origin["rpy"], f"{path}.origin.rpy", 3),
        axis=axis,
    )


def _chain(r: _Reader, name: str, raw: Any) -> Chain:
    path = f"chains.{name}"
    m = r.mapping(raw, path, ("mount", "joints", "collision", "named_poses"), ("tool",))
    mount = r.mapping(m["mount"], f"{path}.mount", ("parent", "xyz", "rpy"))
    if not isinstance(m["joints"], list) or not m["joints"]:
        r.fail(f"{path}.joints", "expected a non-empty list")
    joints = tuple(_joint(r, j, f"{path}.joints[{i}]") for i, j in enumerate(m["joints"]))
    seen = set()
    for j in joints:
        if j.name in seen:
            r.fail(f"{path}.joints", f"joint name {j.name} appears twice")
        seen.add(j.name)

    # Entry i is on link i (base = 0, then the link after each joint); links past the list have no geometry.
    if not isinstance(m["collision"], list) or not 1 <= len(m["collision"]) <= len(joints) + 1:
        r.fail(f"{path}.collision", f"expected 1 to {len(joints) + 1} entries (base, then one per joint)")
    collision = []
    for i, c in enumerate(m["collision"]):
        cp = f"{path}.collision[{i}]"
        cm = r.mapping(c, cp, ("link", "shape", "size"))
        expected_link = "base" if i == 0 else f"link{i}"
        if cm["link"] != expected_link:
            r.fail(f"{cp}.link", f"entry {i} is placed on {expected_link}, got {cm['link']!r}")
        if cm["shape"] not in SHAPES:
            r.fail(f"{cp}.shape", f"must be one of {SHAPES}, got {cm['shape']!r}")
        size = r.vector(cm["size"], f"{cp}.size", 1)
        if size[0] <= 0:
            r.fail(f"{cp}.size", "radius must be > 0")
        collision.append(Collision(r.text(cm["link"], f"{cp}.link"), cm["shape"], size))

    tool = None
    if "tool" in m:
        tool = r.vector(r.mapping(m["tool"], f"{path}.tool", ("xyz",))["xyz"], f"{path}.tool.xyz", 3)

    poses_raw = m["named_poses"]
    if not isinstance(poses_raw, dict) or "home" not in poses_raw:
        r.fail(f"{path}.named_poses", "expected a mapping with at least 'home'")
    poses: Dict[str, Tuple[float, ...]] = {}
    for pose_name, values in poses_raw.items():
        pp = f"{path}.named_poses.{pose_name}"
        if not isinstance(values, list) or len(values) != len(joints):
            r.fail(pp, f"pose {pose_name} needs {len(joints)} values, got {values!r}")
        q = tuple(r.number(v, f"{pp}[{i}]") for i, v in enumerate(values))
        for j, v in zip(joints, q):
            if not j.lower <= v <= j.upper:
                r.fail(pp, f"pose {pose_name}: joint {j.name} = {v} is outside [{j.lower}, {j.upper}]")
        poses[pose_name] = q
    poses.setdefault("safe", poses["home"])

    parent = r.text(mount["parent"], f"{path}.mount.parent")
    if parent not in MOUNT_PARENTS:
        r.fail(f"{path}.mount.parent", f"must be one of {MOUNT_PARENTS}, got {parent!r}")

    return Chain(
        name=name,
        mount_parent=parent,
        mount_xyz=r.vector(mount["xyz"], f"{path}.mount.xyz", 3),
        mount_rpy=r.vector(mount["rpy"], f"{path}.mount.rpy", 3),
        joints=joints,
        collision=tuple(collision),
        tool_xyz=tool,
        named_poses=poses,
    )


def _check_chains_agree(r: _Reader, chains: Tuple[Chain, ...]) -> None:
    """The core applies the first chain's joint limits and tool to every chain: the others must match them."""
    counts = {c.name: len(c.joints) for c in chains}
    if len(set(counts.values())) > 1:
        r.fail("chains", f"every chain must have the same number of joints, got {counts}")
    first = chains[0]
    for chain in chains[1:]:
        for i, (a, b) in enumerate(zip(first.joints, chain.joints)):
            for f in ("lower", "upper", "velocity", "effort", "acceleration"):
                if getattr(a, f) != getattr(b, f):
                    r.fail(f"chains.{chain.name}.joints[{i}].{f}",
                           f"{getattr(b, f)} differs from chain {first.name}'s {getattr(a, f)}; "
                           f"every chain must have the same joint limits")
        if chain.tool_xyz != first.tool_xyz:
            r.fail(f"chains.{chain.name}.tool", f"differs from chain {first.name}'s; every chain must have the same tool")


def parse_arm_description(data: Any, source: str = "<dict>") -> ArmDescription:
    r = _Reader(source)
    if not isinstance(data, dict):
        r.fail("", "expected a mapping")
    # A newer file gets the version error, not an error about a key this core does not know yet.
    if "version" in data:
        _check_version(r, data["version"])
    m = r.mapping(data, "", ("format", "version", "name", "collision_margin", "chains"))
    if m["format"] != FORMAT:
        r.fail("format", f"expected {FORMAT!r}, got {m['format']!r}")
    version = _check_version(r, m["version"])
    if not isinstance(m["chains"], dict) or not m["chains"]:
        r.fail("chains", "expected a non-empty mapping of chain name to chain")
    chains = tuple(_chain(r, str(name), raw) for name, raw in m["chains"].items())
    _check_chains_agree(r, chains)
    if len(chains) == 1 and (chains[0].mount_xyz != (0.0, 0.0, 0.0) or chains[0].mount_rpy != (0.0, 0.0, 0.0)):
        r.fail(f"chains.{chains[0].name}.mount", "a single chain is at the world origin: xyz and rpy must be zero")
    return ArmDescription(
        version=version,
        name=r.text(m["name"], "name"),
        collision_margin=r.number(m["collision_margin"], "collision_margin"),
        chains=chains,
    )


def load_arm_description(path: Path) -> ArmDescription:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise DescriptionError(f"{path}: not valid YAML: {exc}") from None
    return parse_arm_description(data, source=str(path))


def joint_names(desc: ArmDescription) -> List[str]:
    return [j.name for j in desc.chains[0].joints]
