"""Ground-truth log for the L1 conformance checks: one JSON line per sample, ``{"t": s, "chains": {<chain>: [rad...]}}``.

A stand-in or fake hardware writes the arm's actual joint positions here (path from ``ARM_TRUTH_LOG``), in the
description's joint order; a gripper's position (0 closed .. 1 open) goes in the extra key ``end_effector``;
``t`` is wall-clock seconds (``time.time()``), the same clock as message stamps.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np


class TruthLog:
    """Appends samples to ``path``; with ``path`` ``None`` it writes nothing. Each line is flushed at once."""

    def __init__(self, path: Optional[Path]):
        self._file = None
        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("a", encoding="utf-8")

    def write(self, t: float, chains: Mapping[str, np.ndarray], end_effector: Optional[float] = None) -> None:
        if self._file is None:
            return
        line = {"t": float(t), "chains": {c: [float(x) for x in q] for c, q in chains.items()}}
        if end_effector is not None:
            line["end_effector"] = float(end_effector)
        self._file.write(json.dumps(line, separators=(",", ":")) + "\n")
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def read_truth(path: Path) -> List[Tuple[float, Dict[str, np.ndarray]]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            rows.append((float(d["t"]), {c: np.array(q, dtype=float) for c, q in d["chains"].items()}))
    return rows


def read_end_effector_truth(path: Path) -> List[Tuple[float, float]]:
    """``(t, gripper position)`` of the rows that carry an ``end_effector`` key."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            if "end_effector" in d:
                rows.append((float(d["t"]), float(d["end_effector"])))
    return rows
