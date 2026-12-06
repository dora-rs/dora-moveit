"""arm_api motion records and the in-memory history of the last motions (pure)."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from dora_moveit.arm_api import HISTORY_SIZE

TERMINAL = ("SUCCEEDED", "ABORTED", "CANCELED")


@dataclass
class MotionRecord:
    motion_id: str
    cmd: str
    resource: str
    created: float
    plan_only: bool = False
    state: str = "ACTIVE"
    phase: str = "planning"
    executed: bool = False
    reason: str = ""
    plan: Optional[dict] = None
    result: Optional[str] = None
    handle: Any = None

    def finish(self, state: str, reason: str = "", result: Optional[str] = None) -> bool:
        """End the motion; False (and no change) when it already ended."""
        if self.state in TERMINAL:
            return False
        self.state = state
        self.reason = reason
        self.phase = "done"
        if result is not None:
            self.result = result
        return True

    def as_dict(self, now: float) -> dict:
        out: Dict[str, Any] = {
            "motion_id": self.motion_id, "cmd": self.cmd, "resource": self.resource, "state": self.state,
            "phase": self.phase, "plan_only": self.plan_only, "executed": self.executed, "reason": self.reason,
            "age_s": round(now - self.created, 3),
        }
        if self.plan is not None:
            out["plan"] = self.plan
        if self.result is not None:
            out["result"] = self.result
        return out


class MotionBook:
    """The last ``size`` motion records, oldest first."""

    def __init__(self, size: int = HISTORY_SIZE):
        self._size = size
        self._records: List[MotionRecord] = []

    def add(self, record: MotionRecord) -> None:
        """Keep the newest ``size`` records; the oldest finished record goes first, an active one is never
        evicted (the book exceeds ``size`` only when every record is active)."""
        self._records.append(record)
        while len(self._records) > self._size:
            for i, old in enumerate(self._records):
                if old.state in TERMINAL:
                    del self._records[i]
                    break
            else:
                break

    def get(self, motion_id: str) -> Optional[MotionRecord]:
        for record in reversed(self._records):
            if record.motion_id == motion_id:
                return record
        return None

    def active(self, resource: str) -> Optional[MotionRecord]:
        for record in reversed(self._records):
            if record.resource == resource and record.state == "ACTIVE":
                return record
        return None

    def latest(self, resource: str) -> Optional[MotionRecord]:
        for record in reversed(self._records):
            if record.resource == resource:
                return record
        return None

    def active_records(self) -> List[MotionRecord]:
        return [r for r in self._records if r.state == "ACTIVE"]

    def new_default_id(self, wall_ms: int) -> str:
        base = f"m{wall_ms % 100000000}"
        candidate, n = base, 1
        while self.get(candidate) is not None:
            n += 1
            candidate = f"{base}-{n}"
        return candidate
