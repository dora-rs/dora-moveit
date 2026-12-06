"""Port types 2.1: ``dora_moveit/contracts/port_types.yaml``, the ports the core operators send and receive (2.0: the arm controller contract ports are added; 2.1: optional plan request ids)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import yaml

from dora_moveit.description.versions import contracts_dir

# Field paths of the registry; its fingerprint is in dora_moveit/contracts/versions.yaml.
PORT_TYPE_FIELDS: Tuple[str, ...] = (
    "types",
    "types[].name",
    "types[].encoding",
    "types[].metadata",
    "types[].unit",
    "types[].producers",
    "types[].consumers",
    "types[].note",
    "types[].deprecated",
)

_REQUIRED = ("name", "encoding", "producers", "consumers")
_OPTIONAL = ("metadata", "unit", "note", "deprecated")


@dataclass(frozen=True)
class PortType:
    name: str
    encoding: str
    metadata: Tuple[str, ...]
    unit: Optional[str]
    producers: Tuple[str, ...]
    consumers: Tuple[str, ...]
    note: Optional[str]
    deprecated: Optional[str] = None  # why the core no longer reads or sends it; such a port may have no core user


def load_port_types(path: Optional[Path] = None) -> List[PortType]:
    path = Path(path) if path else contracts_dir() / "port_types.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if set(data) != {"types"}:
        raise ValueError(f"{path}: expected only the key 'types', got {sorted(data)}")
    out, seen = [], set()
    for i, entry in enumerate(data["types"]):
        where = f"{path}: types[{i}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where}: expected a mapping")
        for key in entry:
            if key not in _REQUIRED and key not in _OPTIONAL:
                raise ValueError(f"{where}.{key}: unknown key")
        for key in _REQUIRED:
            if key not in entry:
                raise ValueError(f"{where}.{key}: missing")
        if entry["name"] in seen:
            raise ValueError(f"{where}: {entry['name']} registered twice")
        seen.add(entry["name"])
        out.append(PortType(
            name=entry["name"],
            encoding=entry["encoding"],
            metadata=tuple(entry.get("metadata") or ()),
            unit=entry.get("unit"),
            producers=tuple(entry["producers"] or ()),
            consumers=tuple(entry["consumers"] or ()),
            note=entry.get("note"),
            deprecated=entry.get("deprecated"),
        ))
    return out
