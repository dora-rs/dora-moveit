"""The core's L2 app: drives the arm through MoveGroup and records what happened for ``checks.judge_l2``.

Runs as the ``app`` node of a rendered flow (``uses: [move_group]``) with the arm's sim adapter and the core
backbone; every package is tested with this same app. Environment: ``ROBOT_DESCRIPTION`` (set by the renderer),
``L2_RECORD`` (the JSON lines record, see ``checks.py``), ``L2_STOP_CONFIRM_TIMEOUT_S`` (the contract's
``stop_confirm_timeout_s`` the run is judged by, ``--set`` included; default the contract default).

Scenarios, in order (each judged by one check):

1. boot: 3 s with no request (``L2.boot_still``);
2. reach: ``go()`` to every named pose of the chain, in the description's order, then to the point that moves
   each joint 20 % of its range toward the middle of its range (the L1 rule, ``arm_l1.scenarios``) (``L2.reach``);
3. stop: ``go(wait=False)`` toward a far point (each joint to 25 % or 75 % of its range, whichever is farther),
   ``stop()`` once the arm has covered a third of the way, then watch 1 s (``L2.stop``);
4. estop: ``estop()``, then ``go()`` 20 % toward the middle, which must fail without motion (``L2.estop``);
5. release: ``release()``, then the same ``go()``, which must succeed (``L2.release``);
6. end: the app records ``end`` and exits; the suite stops the dataflow and records how it ended (``L2.shutdown``).

Every ``arm_joint_state`` the app receives is recorded (MoveGroup reads the node through ``RecordingNode``).
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from arm_l1.scenarios import LIMIT_MARGIN, OFFSET_FRACTION  # noqa: E402
from dora_moveit.controller.messages import DEFAULTS  # noqa: E402
from dora_moveit.controller.state_input import StateInput, require_description  # noqa: E402

BOOT_S = 3.0
SETTLE_S = 0.3           # watched after each go() before the next request
GO_TIMEOUT_S = 30.0
MOVE_START_TIMEOUT_S = 15.0  # stop scenario: the arm must have covered STOP_AT of the way by then
STOP_AT = 1.0 / 3.0
STOP_MARGIN_S = 1.0      # stop() waits the contract's stop_confirm_timeout_s plus this; the judge holds it to the contract
AFTER_STOP_S = 1.0
LATCH_WAIT_S = 2.0
RELEASE_TIMEOUT_S = 3.0
FAR_FRACTION = 0.25


class Record:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = path.open("w", encoding="utf-8")

    def write(self, event: str, **fields) -> None:
        fields.setdefault("t", time.time())
        self.fh.write(json.dumps({"event": event, **fields}) + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


class RecordingNode:
    """A dora node whose ``next()`` also records every ``arm_joint_state`` and the gate's ``latched``."""

    def __init__(self, node, record: Record, state_input: StateInput):
        self._node, self._record, self._input = node, record, state_input
        self.latched = None

    def next(self, timeout=None):
        event = self._node.next(timeout=timeout)
        if event is not None and event.get("type") == "INPUT":
            if event["id"] == "arm_joint_state":
                q = self._input.read(event["value"])
                if q is not None:
                    self._record.write("state", q={c: [float(x) for x in v] for c, v in q.items()})
            elif event["id"] == "gate_status":
                try:
                    self.latched = json.loads(bytes(event["value"].to_pylist()).decode("utf-8")).get("latched")
                except Exception:  # noqa: BLE001 - MoveGroup reports a bad gate_status itself
                    pass
        return event

    def __getattr__(self, name):
        return getattr(self._node, name)


def toward_middle(q, lower, upper, fraction=OFFSET_FRACTION):
    direction = np.where(q <= (lower + upper) / 2, 1.0, -1.0)
    return np.clip(q + direction * fraction * (upper - lower), lower + LIMIT_MARGIN, upper - LIMIT_MARGIN)


def far_point(q, lower, upper):
    rng = upper - lower
    return np.where(q <= (lower + upper) / 2, lower + (1 - FAR_FRACTION) * rng, lower + FAR_FRACTION * rng)


def run(record: Record) -> None:
    from dora import Node

    from dora_moveit.workflow.move_group import MoveGroup

    desc = require_description("L2 app")
    node = RecordingNode(Node(), record, StateInput.from_description(desc, "L2 app"))
    mg = MoveGroup("arm", node=node)
    chain = next(c for c in desc.chains if c.name == mg._chain)
    lower = np.array([j.lower for j in chain.joints])
    upper = np.array([j.upper for j in chain.joints])
    record.write("start", chain=chain.name, joints=[j.name for j in chain.joints])

    def idle(seconds: float) -> None:
        mg._poll_until(lambda: False, timeout=seconds)

    def current() -> np.ndarray:
        return np.array(mg.get_current_joint_values(), dtype=float)

    def go(phase: str, label: str, target, timeout: float = GO_TIMEOUT_S) -> bool:
        target = np.asarray(target, dtype=float)
        t0 = time.time()
        ok = bool(mg.go(target.tolist(), wait=True, timeout=timeout))
        t1 = time.time()
        idle(SETTLE_S)
        record.write("go", phase=phase, label=label, target=target.tolist(), t0=t0, t1=t1, ok=ok,
                     t_settled=time.time())
        print(f"[l2 app] {phase} {label}: go() -> {ok}", flush=True)
        return ok

    # 1. boot
    t0 = time.time()
    idle(BOOT_S)
    record.write("boot", t0=t0, t1=time.time())
    if mg.is_stopped:
        return

    # 2. reach
    for name, pose in chain.named_poses.items():
        go("reach", f"pose:{name}", pose)
    go("reach", "offset", toward_middle(current(), lower, upper))
    if mg.is_stopped:
        return

    # 3. stop in motion
    start = current()
    far = far_point(start, lower, upper)
    t0 = time.time()
    mg.go(far.tolist(), wait=False)
    record.write("go", phase="stop", label="far", target=far.tolist(), t0=t0, t1=time.time(), ok=True,
                 t_settled=time.time(), wait=False)
    span = float(np.abs(far - start).max())
    mg._poll_until(lambda: float(np.abs(current() - start).max()) >= STOP_AT * span, timeout=MOVE_START_TIMEOUT_S)
    stop_timeout = float(os.environ.get("L2_STOP_CONFIRM_TIMEOUT_S") or DEFAULTS.stop_confirm_timeout_s) + STOP_MARGIN_S
    t0 = time.time()
    ok = bool(mg.stop(wait=True, timeout=stop_timeout))
    record.write("stop", t0=t0, t1=time.time(), ok=ok, timeout=stop_timeout)
    print(f"[l2 app] stop() -> {ok}", flush=True)
    idle(AFTER_STOP_S)
    if mg.is_stopped:
        return

    # 4. estop, then a go() that must fail
    target = toward_middle(current(), lower, upper)
    t0 = time.time()
    mg.estop("l2_estop")
    mg._poll_until(lambda: node.latched is True, timeout=LATCH_WAIT_S)
    record.write("estop", t=t0, latched=node.latched)
    idle(SETTLE_S)
    go("estop", "while latched", target)
    if mg.is_stopped:
        return

    # 5. release, then the same go() must succeed
    t0 = time.time()
    ok = bool(mg.release(timeout=RELEASE_TIMEOUT_S))
    record.write("release", t0=t0, t1=time.time(), ok=ok)
    print(f"[l2 app] release() -> {ok}", flush=True)
    go("release", "after release", target)

    # 6. end
    record.write("end")
    mg.shutdown()


def main() -> int:
    record = Record(Path(os.environ["L2_RECORD"]))
    try:
        run(record)
        return 0
    except Exception as exc:  # noqa: BLE001 - recorded for the judge, then the node fails
        record.write("error", message=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1
    finally:
        record.close()


if __name__ == "__main__":
    sys.exit(main())
