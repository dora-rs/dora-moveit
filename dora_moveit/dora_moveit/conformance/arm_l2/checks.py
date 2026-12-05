"""L2 judging: ``judge_l2(record, desc, d)`` reads only the record of one L2 run (``app.py`` writes it, the suite
appends how the dataflow ended) and returns one ``Check`` per id in ``L2_IDS``.

Record (JSON lines, every event has ``t``, wall seconds):

- ``start``: ``chain`` (the chain MoveGroup moves), ``joints``;
- ``state``: every ``arm_joint_state`` the app received, ``q: {chain: [positions in description order]}``;
- ``boot``: ``t0``, ``t1`` of the 3 s with no request after MoveGroup connected;
- ``go``: ``phase`` (reach, stop, estop, release), ``label``, ``target``, ``t0``, ``t1`` (go returned), ``ok``,
  ``t_settled`` (the app watched until then before its next request);
- ``stop``: ``t0`` (stop() called), ``t1`` (it returned), ``ok``, ``timeout``;
- ``estop``: ``latched`` (the gate reported it); ``release``: ``t0``, ``t1``, ``ok``;
- ``end``: the app is done; ``error``: ``message`` (the app failed);
- ``dataflow_exit`` (written by the suite): ``exit_code``, ``stopped`` (self, interrupt or kill), ``tracebacks``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from dora_moveit.conformance.arm_check.report import Check
from dora_moveit.controller.messages import ContractDefaults

L2_IDS = ("L2.boot_still", "L2.reach", "L2.stop", "L2.estop", "L2.release", "L2.shutdown")

# Simulation noise margin on top of the contract's still_position_eps, for "the arm did not move" in a physics
# simulation: a position-servoed MuJoCo joint need not be exactly still (contacts, integration, the servo's residual,
# a model's own gains). Measured on the reference arm through dora-mujoco (2026-12): 0 rad over the 3 s boot,
# under 1e-5 rad in the 0.5 s after a confirmed stop, 0 rad during the go() refused under estop. The margin is the
# size of still_position_eps itself (0.002 rad): room for a package's heavier or contact-rich model, and still 100x
# below the smallest L2 move (a 20 % offset of a joint range, at most 0.5 rad: 0.2 rad of a 1 rad joint).
NOISE_MARGIN = 0.002
BOOT_S = 3.0            # the app idles this long after connecting
BOOT_MIN_S = 2.9        # the record must cover at least this much of it
MOVING_WINDOW_S = 0.2   # "moving when stop was sent": speed over this window before stop()
STOP_WATCH_S = 0.5      # after the stop is confirmed the arm must stay still this long
STOP_WATCH_MIN_S = 0.4  # ...and the record must cover at least this much of it
SHUTDOWN_DEADLINE_S = 10.0  # from the app's end to the dataflow's exit (the suite stops it as Ctrl-C would)


def load_record(path: Path) -> List[dict]:
    """The events of a record file; a partial last line (a crash while writing) is dropped."""
    events = []
    if not Path(path).exists():
        return events
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(e, dict) and "event" in e:
            events.append(e)
    return events


def skip_all(reason: str) -> List[Check]:
    return [Check(i, "SKIP", reason) for i in L2_IDS]


class _States:
    """The ``state`` events of one chain as arrays: times ``ts`` and positions ``q`` (samples x joints)."""

    def __init__(self, record: Sequence[dict], chain: str, joints: Sequence[str]):
        rows = [(e["t"], e["q"][chain]) for e in record if e["event"] == "state" and chain in e.get("q", {})]
        self.joints = list(joints)
        self.ts = np.array([r[0] for r in rows], dtype=float)
        self.q = np.array([r[1] for r in rows], dtype=float).reshape(len(rows), len(joints))

    def window(self, t0: float, t1: float) -> Tuple[np.ndarray, np.ndarray]:
        m = (self.ts >= t0 - 1e-9) & (self.ts <= t1 + 1e-9)
        return self.ts[m], self.q[m]

    def travel(self, t0: float, t1: float) -> Optional[Tuple[float, str, float]]:
        """Largest distance from the window's first sample (rad), its joint, and the time the window covers."""
        ts, q = self.window(t0, t1)
        if len(ts) < 2:
            return None
        dev = np.abs(q - q[0]).max(axis=0)
        j = int(np.argmax(dev))
        return float(dev[j]), self.joints[j], float(ts[-1] - ts[0])

    def last(self, t0: float, t1: float) -> Optional[np.ndarray]:
        _, q = self.window(t0, t1)
        return q[-1] if len(q) else None


def _one(record: Sequence[dict], event: str, **match) -> Optional[dict]:
    return next((e for e in record if e["event"] == event and all(e.get(k) == v for k, v in match.items())), None)


def _missing(what: str) -> str:
    return f"no {what} in the record (the L2 app did not get that far; see dora.log next to the record)"


def judge_l2(record: Sequence[dict], desc, d: ContractDefaults) -> List[Check]:
    record = sorted(record, key=lambda e: e.get("t", e.get("t0", 0.0)))
    start = _one(record, "start")
    chain = start["chain"] if start else desc.chains[0].name
    joints = next((tuple(j.name for j in c.joints) for c in desc.chains if c.name == chain), ())
    states = _States(record, chain, joints)
    still = d.still_position_eps + NOISE_MARGIN
    return [_boot_still(record, states, still), _reach(record, states, d), _stop(record, states, d, still),
            _estop(record, states, still), _release(record), _shutdown(record)]


def _boot_still(record, states: _States, still: float) -> Check:
    cid = "L2.boot_still"
    boot = _one(record, "boot")
    if boot is None:
        return Check(cid, "FAIL", _missing("boot phase"))
    if not len(states.ts):
        return Check(cid, "FAIL", "no arm_joint_state recorded")
    got = states.travel(float(states.ts[0]), boot["t1"])
    if got is None or got[2] < BOOT_MIN_S:
        covered = 0.0 if got is None else got[2]
        return Check(cid, "FAIL", f"the record covers {covered:.2f} s of the boot phase (need {BOOT_MIN_S} s)")
    moved, joint, covered = got
    detail = (f"moved {moved:.4f} rad ({joint}) in {covered:.2f} s with no request (limit {still:.4f} = "
              f"still_position_eps + sim noise margin {NOISE_MARGIN})")
    return Check(cid, "PASS" if moved < still else "FAIL", detail)


def _reach(record, states: _States, d: ContractDefaults) -> Check:
    cid = "L2.reach"
    goes = [e for e in record if e["event"] == "go" and e.get("phase") == "reach"]
    if not goes:
        return Check(cid, "FAIL", _missing("reach go()"))
    problems, worst = [], (0.0, "", "")
    for g in goes:
        if not g.get("ok"):
            problems.append(f"{g['label']}: go() returned False")
            continue
        q = states.last(g["t1"], g.get("t_settled", g["t1"]))
        if q is None:
            problems.append(f"{g['label']}: no arm_joint_state after go() returned")
            continue
        err = np.abs(q - np.asarray(g["target"], dtype=float))
        j = int(np.argmax(err))
        if err[j] >= d.arrival_tolerance:
            problems.append(f"{g['label']}: go() returned True but {states.joints[j]} error {err[j]:.3f} rad "
                            f"(limit {d.arrival_tolerance})")
        elif err[j] >= worst[0]:
            worst = (float(err[j]), states.joints[j], g["label"])
    if problems:
        return Check(cid, "FAIL", "; ".join(problems))
    return Check(cid, "PASS", f"{len(goes)} targets ({', '.join(g['label'] for g in goes)}) reached; largest "
                              f"measured error {worst[0]:.4f} rad ({worst[1]}, {worst[2]}) < {d.arrival_tolerance}")


def _stop(record, states: _States, d: ContractDefaults, still: float) -> Check:
    cid = "L2.stop"
    stop = _one(record, "stop")
    if stop is None:
        return Check(cid, "FAIL", _missing("stop()"))
    problems = []
    ts, q = states.window(stop["t0"] - MOVING_WINDOW_S, stop["t0"])
    if len(ts) < 2 or ts[-1] - ts[0] <= 0:
        problems.append("no arm_joint_state just before stop() (cannot tell the arm was moving)")
    else:
        speed = float(np.abs(q[-1] - q[0]).max() / (ts[-1] - ts[0]))
        if speed <= d.stop_velocity:
            problems.append(f"the arm was not moving when stop() was called ({speed:.3f} rad/s <= stop_velocity "
                            f"{d.stop_velocity}): the scenario did not test a stop in motion")
    took = stop["t1"] - stop["t0"]
    if not stop.get("ok"):
        problems.append(f"stop() returned False: not confirmed within {stop.get('timeout', '?')} s")
    elif took > d.stop_confirm_timeout_s:
        problems.append(f"stop() confirmed after {took:.2f} s (contract: {d.stop_confirm_timeout_s} s)")
    after = states.travel(stop["t1"], stop["t1"] + STOP_WATCH_S)
    if stop.get("ok"):
        if after is None or after[2] < STOP_WATCH_MIN_S:
            problems.append(f"the record does not cover {STOP_WATCH_MIN_S} s after the stop was confirmed")
        elif after[0] >= still:
            problems.append(f"moved {after[0]:.4f} rad ({after[1]}) in the {after[2]:.2f} s after the stop was "
                            f"confirmed (limit {still:.4f})")
    if problems:
        return Check(cid, "FAIL", "; ".join(problems))
    return Check(cid, "PASS", f"stop() during the motion confirmed in {took:.2f} s (contract "
                              f"{d.stop_confirm_timeout_s} s); then moved {after[0]:.4f} rad in {after[2]:.2f} s")


def _estop(record, states: _States, still: float) -> Check:
    cid = "L2.estop"
    estop = _one(record, "estop")
    go = _one(record, "go", phase="estop")
    if estop is None or go is None:
        return Check(cid, "FAIL", _missing("estop() and the go() after it"))
    moved = states.travel(go["t0"], go.get("t_settled", go["t1"]))
    moved_text = "no arm_joint_state during it" if moved is None else f"moved {moved[0]:.4f} rad ({moved[1]})"
    problems = []
    if go.get("ok"):
        problems.append("go() succeeded while the estop was latched")
    if moved is None or moved[0] >= still:
        problems.append(f"the arm {moved_text}" if moved else moved_text)
    detail = f"go() after estop() returned {bool(go.get('ok'))}; {moved_text} (limit {still:.4f})"
    if estop.get("latched") is False:
        detail += "; the gate did not report latched"
    if problems:
        return Check(cid, "FAIL", "; ".join(problems) + f" ({detail})")
    return Check(cid, "PASS", detail)


def _release(record) -> Check:
    cid = "L2.release"
    rel = _one(record, "release")
    go = _one(record, "go", phase="release")
    if rel is None or go is None:
        return Check(cid, "FAIL", _missing("release() and the go() after it"))
    detail = f"release() returned {bool(rel.get('ok'))}, the go() after it returned {bool(go.get('ok'))}"
    return Check(cid, "PASS" if rel.get("ok") and go.get("ok") else "FAIL", detail)


def _shutdown(record) -> Check:
    cid = "L2.shutdown"
    errors = [e for e in record if e["event"] == "error"]
    end = _one(record, "end")
    ex = _one(record, "dataflow_exit")
    problems = [f"the L2 app failed: {e.get('message', '')}" for e in errors]
    if end is None and not errors:
        problems.append(_missing("app end"))
    if ex is None:
        problems.append("no dataflow_exit in the record (the suite did not see the dataflow end)")
    else:
        if ex.get("exit_code") != 0:
            problems.append(f"dora run exited with {ex.get('exit_code')} (a node failed)")
        if ex.get("tracebacks"):
            problems.append(f"{ex['tracebacks']} Python traceback(s) in dora.log")
        if ex.get("stopped") == "kill":
            problems.append("the dataflow had to be killed")
        if end is not None:
            took = ex["t"] - end["t"]
            if took > SHUTDOWN_DEADLINE_S:
                problems.append(f"the dataflow exited {took:.1f} s after the app ended (limit {SHUTDOWN_DEADLINE_S} s)")
    if problems:
        return Check(cid, "FAIL", "; ".join(problems))
    took = ex["t"] - end["t"]
    how = {"self": "by itself", "interrupt": "on SIGINT (as Ctrl-C) after the app ended"}.get(ex.get("stopped"), "")
    return Check(cid, "PASS", f"the dataflow exited {how} {took:.1f} s after the app ended, exit 0, no traceback")
