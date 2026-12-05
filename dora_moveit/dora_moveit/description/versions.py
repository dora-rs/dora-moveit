"""Interface versions of dora-moveit and the version-range check for packages.

The one place the versions are declared is ``versions.yaml`` in the ``contracts``
directory of this package (rules: ``contracts/README.md`` at the repository root). A package manifest's
``requires`` maps an interface name to a range such as ``">=1.0,<2"``; it is
checked against this table before any other file of the package is read.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import yaml

Version = Tuple[int, int]

CONTRACTS_ENV = "DORA_MOVEIT_CONTRACTS"
PACKAGE_CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"

_CLAUSE = re.compile(r"^(>=|<=|==|>|<)(\d+)(?:\.(\d+))?$")
_VERSION = re.compile(r"^(\d+)\.(\d+)$")


class VersionError(ValueError):
    """A version or version range is malformed or not supported."""


@dataclass(frozen=True)
class InterfaceVersion:
    name: str
    version: Version
    owner: str
    doc: str
    fingerprint: Optional[str]


@dataclass(frozen=True)
class VersionRange:
    text: str
    clauses: Tuple[Tuple[str, Version], ...]

    def contains(self, v: Version) -> bool:
        for op, bound in self.clauses:
            ok = {
                ">=": v >= bound,
                "<=": v <= bound,
                "==": v == bound,
                ">": v > bound,
                "<": v < bound,
            }[op]
            if not ok:
                return False
        return True


def parse_version(text: str) -> Version:
    m = _VERSION.match(str(text).strip())
    if not m:
        raise VersionError(f"version {text!r} is not MAJOR.MINOR")
    return int(m.group(1)), int(m.group(2))


def format_version(v: Version) -> str:
    return f"{v[0]}.{v[1]}"


def parse_range(text: str) -> VersionRange:
    """Parse a comma-separated range such as ``>=1.0,<2`` (``<2`` means ``<2.0``)."""
    parts = [p.strip() for p in str(text).split(",")]
    if not text or not str(text).strip() or any(not p for p in parts):
        raise VersionError(f"version range {text!r} is empty or has an empty clause")
    clauses = []
    for part in parts:
        m = _CLAUSE.match(part)
        if not m:
            raise VersionError(
                f"version range {text!r}: clause {part!r} is not <op>MAJOR[.MINOR] "
                f"with <op> one of >=, >, <=, <, =="
            )
        clauses.append((m.group(1), (int(m.group(2)), int(m.group(3) or 0))))
    return VersionRange(str(text), tuple(clauses))


def contracts_dir() -> Path:
    """The contracts directory: ``$DORA_MOVEIT_CONTRACTS`` or the one inside the package."""
    override = os.environ.get(CONTRACTS_ENV)
    path = Path(override) if override else PACKAGE_CONTRACTS
    if not (path / "versions.yaml").is_file():
        raise VersionError(
            f"no versions.yaml in {path}; set {CONTRACTS_ENV} to a directory "
            f"that holds versions.yaml and port_types.yaml"
        )
    return path


def load_versions(path: Optional[Path] = None) -> Dict[str, InterfaceVersion]:
    path = Path(path) if path else contracts_dir() / "versions.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out = {}
    for name, entry in (data.get("interfaces") or {}).items():
        out[name] = InterfaceVersion(
            name=name,
            version=parse_version(entry["version"]),
            owner=entry["owner"],
            doc=entry["doc"],
            fingerprint=entry.get("fingerprint"),
        )
    return out


def check_requires(requires: Dict[str, str], versions: Dict[str, InterfaceVersion]) -> List[str]:
    """Errors for every ``requires`` entry this core does not satisfy; empty means compatible."""
    errors = []
    for name, text in (requires or {}).items():
        if name not in versions:
            errors.append(f"requires {name} {text}: this dora-moveit has no interface named {name!r}")
            continue
        try:
            rng = parse_range(text)
        except VersionError as exc:
            errors.append(f"requires {name}: {exc}")
            continue
        have = versions[name].version
        if not rng.contains(have):
            errors.append(
                f"the package needs {name} {text}, this dora-moveit has {name} {format_version(have)}"
            )
    return errors


def fingerprint(fields: Iterable[str]) -> str:
    """16 hex digits over the sorted field names: changes when a field is added, removed or renamed."""
    joined = "\n".join(sorted(fields))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]
