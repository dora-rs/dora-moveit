"""Check results, the level they add up to, and the unified ``report.json``."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

STATUSES = ("PASS", "FAIL", "SKIP")


@dataclass(frozen=True)
class Check:
    id: str
    status: str  # PASS | FAIL | SKIP
    detail: str = ""

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"check {self.id}: status {self.status!r}, expected one of {list(STATUSES)}")

    def as_dict(self) -> Dict[str, str]:
        return {"id": self.id, "status": self.status, "detail": self.detail}


def level_of(checks_by_level: Dict[int, List[Check]]) -> str:
    """``"L0"``, ``"L1"``, ``"L2"`` or ``"none"``: the last level of an unbroken run from L0 whose checks all PASS.
    A SKIP stops the level exactly as a FAIL does; a level that was not run (or has no checks) stops it too."""
    reached = "none"
    for n in (0, 1, 2):
        checks = checks_by_level.get(n)
        if not checks or any(c.status != "PASS" for c in checks):
            break
        reached = f"L{n}"
    return reached


def write_report(work: Path, payload: dict) -> Path:
    """``<work>/report.json``."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    path = work / "report.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def git_commit(directory: Path) -> Optional[str]:
    """``git -C <directory> rev-parse HEAD``, or None when it is not a git checkout (or git is missing)."""
    try:
        out = subprocess.run(["git", "-C", str(directory), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    text = out.stdout.strip()
    return text if out.returncode == 0 and text else None
