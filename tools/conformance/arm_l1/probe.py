"""L1 probe node: plays one scenario against the adapter under test and records everything it sends and gets.

Environment:
    L1_SCENARIO     scenario name (``scenarios.SCENARIOS``)
    L1_MODE         ``setpoint`` or ``trajectory``
    L1_DESCRIPTION  arm description file
    L1_RECORD       record file (JSON lines, written fresh)

Inputs: ``arm_joint_state``, ``arm_status`` (from the adapter), ``tick`` (a dora timer, 10 ms).
Outputs: ``joint_setpoint``, ``joint_trajectory``, ``stop``, ``estop``, ``release`` (to the adapter).

Record line: ``{"t": s, "dir": "sent"|"got", "port": str, "msg": <decoded JSON or null>, "raw": <hex, only when
the bytes are not JSON>}``; ``t`` is this process's ``time.time()``. The script starts at the first
``arm_joint_state`` the probe receives; its setpoints are built from that measured position. At the script's End
the probe exits, which closes the adapter's inputs.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arm_l1.scenarios import SCENARIOS, Arm, Ctx, Player, build  # noqa: E402
from dora_moveit.controller.messages import DEFAULTS  # noqa: E402
from dora_moveit.description.arm import load_arm_description  # noqa: E402

FIRST_STATE_TIMEOUT_S = 10.0


class Recorder:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("w", encoding="utf-8")

    def write(self, t: float, direction: str, port: str, raw: bytes) -> Optional[object]:
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            msg = None
        e = {"t": t, "dir": direction, "port": port, "msg": msg}
        if msg is None:
            e["raw"] = raw.hex()
        self.f.write(json.dumps(e, separators=(",", ":")) + "\n")
        self.f.flush()
        return msg

    def close(self) -> None:
        self.f.close()


def _bytes(value) -> bytes:
    try:
        return bytes(value.to_pylist())
    except (AttributeError, TypeError, ValueError):
        return b""


def main() -> None:
    from dora import Node

    name, mode = os.environ["L1_SCENARIO"], os.environ["L1_MODE"]
    if name not in SCENARIOS:
        raise SystemExit(f"L1_SCENARIO={name!r} is not a scenario ({sorted(SCENARIOS)})")
    arm = Arm.from_description(load_arm_description(Path(os.environ["L1_DESCRIPTION"])))
    rec = Recorder(Path(os.environ["L1_RECORD"]))
    node = Node()
    t_start = time.time()
    player: Optional[Player] = None
    ctx: Optional[Ctx] = None
    seq = 0
    try:
        for event in node:
            if event["type"] == "STOP":
                break
            if event["type"] != "INPUT":
                continue
            now = time.time()
            port = event["id"]
            if port in ("arm_joint_state", "arm_status"):
                msg = rec.write(now, "got", port, _bytes(event["value"]))
                if port == "arm_joint_state" and isinstance(msg, dict):
                    try:
                        q = arm.from_state(msg)
                    except (KeyError, TypeError, ValueError):
                        q = None
                    if q is not None:
                        if ctx is None:
                            ctx = Ctx(q=q)
                            player = Player(build(name, arm, q, mode, DEFAULTS))
                            player.start(now)
                        ctx.q = q
                elif port == "arm_status" and isinstance(msg, dict) and player is not None:
                    player.on_status(msg)
            if player is None:
                if now - t_start > FIRST_STATE_TIMEOUT_S:
                    print(f"[l1 probe] no usable arm_joint_state within {FIRST_STATE_TIMEOUT_S} s", flush=True)
                    break
                continue
            for out_port, payload in player.poll(now, ctx):
                if isinstance(payload, dict):
                    if out_port == "joint_setpoint":
                        payload = dict(payload, seq=seq)
                        seq += 1
                    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                else:
                    raw = bytes(payload)
                rec.write(time.time(), "sent", out_port, raw)
                node.send_output(out_port, pa.array(list(raw), type=pa.uint8()))
            if player.done:
                break
    finally:
        rec.close()


if __name__ == "__main__":
    main()
