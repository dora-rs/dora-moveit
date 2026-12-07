"""L1 checks of the arm controller contract (docs/ARM_CONTROLLER_CONTRACT.md, checklist).

Every check is a function ``(rec, truth, spec, lower, upper, d) -> CheckResult``:

- ``rec``: the probe's ``Recording`` of one scenario (what it sent and got, see ``probe.py``);
- ``truth``: the adapter's ground-truth log, ``read_truth()`` rows ``[(t, {chain: positions}), ...]``; for the
  end effector checks (``needs="end_effector"``) the gripper's rows, ``read_end_effector_truth()`` ``[(t, position)]``;
- ``spec``: chain name to joint names (``chain_spec``); ``lower``, ``upper``: chain name to limit arrays;
- ``d``: the contract's tolerances (``ContractDefaults``).

Times: a record event's ``t`` is the probe's ``time.time()``; message stamps and truth times are the adapter's
``time.time()``. Deadlines measured from something the probe sent use the probe's receive times; anything compared
with the truth uses the message stamps. "Still" in the truth follows the contract's D2: the truth's speed (the
difference of two consecutive samples) is below ``stop_velocity``; "came to rest" means every later sample stays
within ``still_position_eps`` of the position at that moment.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from dora_moveit.conformance.arm_l1.scenarios import EE_EFFORT_ID, EE_NAN_ID, EE_RANGE_ID
from dora_moveit.controller.messages import (
    EE_REFUSED_PREFIX,
    ContractDefaults,
    ContractError,
    decode_state,
    decode_status,
    SourceStamp,
    order_by_description,
)
from dora_moveit.controller.source_stamps import SourceTracker, host_boot_id

Status = Literal["PASS", "FAIL", "SKIP"]

# limits the checks set themselves (the contract's defaults are in ``d``)
BOOT_MIN_OBSERVED_S = 2.5        # A1: the boot scenario listens 3 s
STATE_RATE_SLACK_S = 0.02        # A2.state_rate: 95th percentile interval <= 1 / state_min_rate_hz + this
STATUS_RATE_SLACK_S = 0.1        # A2.status_rate: every interval <= status_max_interval_s + this
VELOCITY_MOVING = 0.2            # A2.velocity_honest: judged where the truth is faster than this (rad/s)
VELOCITY_RATIO = (0.5, 2.0)      # reported / true speed, same sign
VELOCITY_SPAN_S = 0.02           # truth velocity: central difference over +- this
VELOCITY_MIN_SAMPLES = 5
FOLLOW_AFTER_S = 1.0             # A3.follow, A6.release_explicit: arrival judged this long after the last command
TRAJ_ARRIVAL_SLACK = 0.002       # A3.traj_arrival: goal_tolerance + this
EXPIRY_MARGIN_S = 0.1            # A4: motion counted from expires_in + this after the last setpoint
EXPIRY_MAX_TRAVEL = 0.05         # A4: rad
EXPIRY_DISCRIMINATING = 2 * EXPIRY_MAX_TRAVEL  # A4: still this far from the target at expires_in + margin
EXPIRY_MIN_OBSERVED_S = 1.0      # A4: observed at least this long after expires_in + margin
EXPIRY_MIN_APPROACH = 2          # A4: x still_position_eps; the truth must first get this much closer to the target
LATCHED_MIN_S = 0.5              # A6.estop_latched: commands keep coming at least this long after confirmed
HOLD_S = 1.0                     # A5.stop_holds: observed after confirmed
RELEASE_ANSWER_S = 1.0           # A6.release_explicit: release answered done within this
LIMIT_SLACK = 0.005              # A7: truth may pass a limit by at most this (rad)
REFUSAL_ANSWER_S = 0.5           # A7: the refusal is reported within this
UPSTREAM_SLACK_S = 0.5           # A8: still within upstream_lost_s + this after the probe's last message
STAMP_MAX_AGE_NS = 1_000_000_000  # A9: a stamp is at most this much older than the probe's receipt
EE_REACHED_TOL = 0.02            # E1: the contract's reference reached_tol (GripperCore's default)
EE_REACHED_SLACK = 0.01          # E1: at 'reached' the truth is within EE_REACHED_TOL + this of the target
EE_HOLD_EPS = 0.02               # E2-E4: the gripper may rise at most this, and range over at most this, while held;
                                 # E1: a 'blocked' close moved more than this toward its target
EE_SETTLE_S = 0.2                # E2, E4: the hold is judged from confirmed + this
EE_HOLD_MIN_S = 0.5              # E2-E4: the truth samples in the hold window (at least 2) span at least this
EE_REFUSAL_ANSWER_S = 0.5        # E2 (the command while latched), E3: each refusal is reported within this


@dataclass(frozen=True)
class CheckResult:
    id: str
    status: Status
    detail: str


@dataclass
class Recording:
    """The probe's events, in time order: ``{"t", "dir": "sent"|"got", "port", "msg", "raw"?}``."""

    events: List[dict]
    mode: Optional[str] = None

    def sent(self, *ports: str) -> List[dict]:
        return [e for e in self.events if e["dir"] == "sent" and (not ports or e["port"] in ports)]

    def got(self, port: str) -> List[dict]:
        return [e for e in self.events if e["dir"] == "got" and e["port"] == port]

    def statuses(self) -> List[dict]:
        """Received ``arm_status`` messages that are JSON objects (others are judged by ``A2.status_rate``)."""
        return [e for e in self.got("arm_status") if isinstance(e.get("msg"), dict)]

    @property
    def t_end(self) -> Optional[float]:
        return self.events[-1]["t"] if self.events else None

    @property
    def effective_mode(self) -> Optional[str]:
        if self.mode:
            return self.mode
        if self.sent("joint_trajectory"):
            return "trajectory"
        if self.sent("joint_setpoint"):
            return "setpoint"
        for e in self.statuses():
            if e["msg"].get("mode") in ("setpoint", "trajectory"):
                return e["msg"]["mode"]
        return None


def load_recording(path: Path, mode: Optional[str] = None) -> Recording:
    events = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    events.sort(key=lambda e: e["t"])
    return Recording(events, mode=mode)


# ---------------------------------------------------------------- helpers

def flat(chains: Dict[str, np.ndarray], spec: Dict[str, Tuple[str, ...]]) -> np.ndarray:
    return np.concatenate([np.asarray(chains[c], dtype=float) for c in spec]) if spec else np.zeros(0)


def joint_labels(spec) -> List[str]:
    return [f"{c}.{j}" for c, names in spec.items() for j in names]


def named_positions(chains: dict, spec) -> np.ndarray:
    """``{chain: {"names": [...], "position": [...]}}`` in the description's order (KeyError if a name is missing)."""
    out = []
    for c, names in spec.items():
        by_name = dict(zip(chains[c]["names"], chains[c]["position"]))
        out.extend(float(by_name[n]) for n in names)
    return np.array(out)


def command_target(e: dict, spec) -> Tuple[np.ndarray, float]:
    """The final position of a sent setpoint or trajectory, and how long the command runs (0 for a setpoint)."""
    msg = e["msg"]
    if e["port"] == "joint_setpoint":
        return named_positions(msg["chains"], spec), 0.0
    last = msg["points"][-1]
    chains = {c: {"names": msg["chains"][c], "position": last["chains"][c]} for c in msg["chains"]}
    return named_positions(chains, spec), float(last["t"])


class Truth:
    def __init__(self, rows, spec):
        self.labels = joint_labels(spec)
        self.ts = np.array([t for t, _ in rows], dtype=float)
        n = sum(len(v) for v in spec.values())
        self.q = np.array([flat(c, spec) for _, c in rows], dtype=float).reshape(len(rows), n)

    def __len__(self):
        return len(self.ts)

    def index_at(self, t: float) -> Optional[int]:
        """The last sample at or before ``t``."""
        i = int(np.searchsorted(self.ts, t, side="right")) - 1
        return i if i >= 0 else None

    def at(self, t: float) -> Optional[np.ndarray]:
        i = self.index_at(t)
        return None if i is None else self.q[i]

    def covers(self, t: float) -> bool:
        return len(self) > 0 and self.ts[-1] >= t - 1e-9

    def speed_at(self, t: float) -> Optional[np.ndarray]:
        """Per joint: |difference of the last two samples at or before t| / their interval."""
        i = self.index_at(t)
        if i is None or i < 1:
            return None
        dt = self.ts[i] - self.ts[i - 1]
        return np.abs(self.q[i] - self.q[i - 1]) / dt if dt > 0 else None

    def velocity_at(self, t: float, span: float = VELOCITY_SPAN_S) -> Optional[np.ndarray]:
        """Central difference of the interpolated truth over ``t +- span``."""
        if len(self) < 2 or t - span < self.ts[0] or t + span > self.ts[-1]:
            return None
        a = np.array([np.interp(t - span, self.ts, self.q[:, j]) for j in range(self.q.shape[1])])
        b = np.array([np.interp(t + span, self.ts, self.q[:, j]) for j in range(self.q.shape[1])])
        return (b - a) / (2 * span)

    def window(self, t0: float, t1: float) -> np.ndarray:
        return self.q[(self.ts >= t0 - 1e-9) & (self.ts <= t1 + 1e-9)]

    def travel(self, t0: float, t1: float, ref: Optional[np.ndarray] = None) -> Tuple[float, int]:
        """Largest |q - ref| over samples in [t0, t1] (ref: position at t0), and the joint."""
        w = self.window(t0, t1)
        if ref is None:
            ref = self.at(t0)
            if ref is None:
                ref = w[0] if len(w) else None
        if ref is None or not len(w):
            return 0.0, 0
        dev = np.abs(w - ref)
        j = int(np.argmax(np.max(dev, axis=0)))
        return float(np.max(dev)), j

    def rest_time(self, t0: float, t1: float, eps: float) -> Optional[float]:
        """Earliest sample time in [t0, t1] from which every later sample up to t1 stays within ``eps``."""
        mask = (self.ts >= t0 - 1e-9) & (self.ts <= t1 + 1e-9)
        idx = np.nonzero(mask)[0]
        if not len(idx):
            return None
        w = self.q[idx]
        suf_max = np.maximum.accumulate(w[::-1], axis=0)[::-1]
        suf_min = np.minimum.accumulate(w[::-1], axis=0)[::-1]
        ok = np.all((suf_max - w < eps) & (w - suf_min < eps), axis=1)
        good = np.nonzero(ok)[0]
        return float(self.ts[idx[good[0]]]) if len(good) else None

    def limit_excess(self, lower: np.ndarray, upper: np.ndarray, t1: Optional[float] = None,
                     beyond_start: bool = False) -> Tuple[float, int]:
        """Largest distance past a limit over samples up to ``t1`` (negative: inside), and the joint.

        ``beyond_start``: per joint and limit, only the part beyond how far the first sample was already past that
        limit counts (an arm resting on its hard stop reads past a limit before anything is commanded)."""
        q = self.q if t1 is None else self.q[self.ts <= t1 + 1e-9]
        if not len(q):
            return 0.0, 0
        below, above = lower - q, q - upper
        if beyond_start:
            below = below - np.maximum(0.0, lower - self.q[0])
            above = above - np.maximum(0.0, self.q[0] - upper)
        ex = np.maximum(below, above)
        j = int(np.argmax(np.max(ex, axis=0)))
        return float(np.max(ex)), j


def _result(id: str, ok: bool, detail: str) -> CheckResult:
    return CheckResult(id, "PASS" if ok else "FAIL", detail)


def _fail(id: str, detail: str) -> CheckResult:
    return CheckResult(id, "FAIL", detail)


def _skip_unless(id: str, rec: Recording, mode: str) -> Optional[CheckResult]:
    m = rec.effective_mode
    if m is not None and m != mode:
        return CheckResult(id, "SKIP", f"{mode} mode only (adapter is in {m} mode)")
    return None


def _first_sent(rec: Recording, port: str) -> Optional[dict]:
    s = rec.sent(port)
    return s[0] if s else None


def _stamp(e: dict) -> float:
    s = e["msg"].get("stamp")
    return float(s) if isinstance(s, (int, float)) and not isinstance(s, bool) else float(e["t"])


def _two_step(id: str, rec: Recording, truth, spec, d: ContractDefaults, port: str) -> CheckResult:
    """``stop`` or ``estop``: answered ``issued`` first, then ``confirmed``, both within stop_confirm_timeout_s of
    sending; at the confirmed stamp the truth is still (speed below stop_velocity)."""
    cmd = _first_sent(rec, port)
    if cmd is None:
        return _fail(id, f"the scenario sent no {port}")
    t_cmd, limit = cmd["t"], d.stop_confirm_timeout_s
    stop_id = (cmd.get("msg") or {}).get("id") if port == "stop" else None

    def field(msg):
        v = msg.get(port)
        if not isinstance(v, dict):
            return None
        if port == "stop" and v.get("id") != stop_id:
            return None
        return v.get("state")

    seen = [(e, field(e["msg"])) for e in rec.statuses() if e["t"] >= t_cmd]
    answers = [(e, s) for e, s in seen if s is not None]
    if not answers:
        return _fail(id, f"no arm_status answered the {port} (sent at +0; looked until "
                         f"+{(rec.t_end or t_cmd) - t_cmd:.2f} s)")
    first_e, first_s = answers[0]
    first_i = next(i for i, (e, _) in enumerate(seen) if e is first_e)
    if first_s != "issued":
        return _fail(id, f"first answer to the {port} was {first_s!r} at +{first_e['t'] - t_cmd:.3f} s, not 'issued'")
    if first_e["t"] - t_cmd > limit:
        return _fail(id, f"'issued' came {first_e['t'] - t_cmd:.3f} s after the {port} (limit {limit} s)")
    confirmed = None
    for e, s in seen[first_i + 1:]:
        if s == "confirmed":
            confirmed = e
            break
        if s == "failed":
            return _fail(id, f"{port} answered 'failed' at +{e['t'] - t_cmd:.3f} s")
        if s is None and port == "estop":
            return _fail(id, f"estop cleared at +{e['t'] - t_cmd:.3f} s before it was confirmed")
    if confirmed is None:
        return _fail(id, f"'issued' at +{first_e['t'] - t_cmd:.3f} s but never 'confirmed' "
                         f"(observed {(rec.t_end or t_cmd) - t_cmd:.2f} s)")
    dt_c = confirmed["t"] - t_cmd
    if dt_c > limit:
        return _fail(id, f"'confirmed' came {dt_c:.3f} s after the {port} (limit {limit} s)")
    T = Truth(truth, spec)
    stamp = _stamp(confirmed)
    speed = T.speed_at(stamp)
    if speed is None:
        return _fail(id, f"no truth samples around 'confirmed' (stamp {stamp:.3f})")
    j = int(np.argmax(speed))
    if speed[j] >= d.stop_velocity:
        return _fail(id, f"'confirmed' at +{dt_c:.3f} s while the truth moved: {T.labels[j]} at "
                         f"{speed[j]:.3f} rad/s (still: < {d.stop_velocity})")
    return CheckResult(id, "PASS", f"issued at +{first_e['t'] - t_cmd:.3f} s, confirmed at +{dt_c:.3f} s "
                                   f"(limit {limit} s), truth speed then {speed[j]:.4f} rad/s")


# ---------------------------------------------------------------- A1, A2

def check_boot_still(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A1.boot_still"
    T = Truth(truth, spec)
    if not len(T):
        return _fail(id, "no truth samples")
    t_end = rec.t_end if rec.t_end is not None else float(T.ts[-1])
    observed = min(t_end, float(T.ts[-1])) - float(T.ts[0])
    if observed < BOOT_MIN_OBSERVED_S:
        return _fail(id, f"truth covers only {observed:.2f} s (need {BOOT_MIN_OBSERVED_S} s)")
    moved, j = T.travel(float(T.ts[0]), t_end, ref=T.q[0])
    return _result(id, moved < d.still_position_eps,
                   f"moved {moved:.4f} rad ({T.labels[j]}) in {observed:.2f} s with no command "
                   f"(limit {d.still_position_eps})")


def check_state_format(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A2.state_format"
    states = rec.got("arm_joint_state")
    if not states:
        return _fail(id, "no arm_joint_state received")
    errors = []
    for e in states:
        msg = e.get("msg")
        try:
            if msg is None:
                raise ContractError("not UTF-8 JSON" + (f" (raw {e['raw'][:40]})" if e.get("raw") else ""))
            st = decode_state(json.dumps(msg).encode("utf-8"))
            order_by_description(st.chains, spec)
        except ContractError as exc:
            errors.append(str(exc))
    if errors:
        return _fail(id, f"{len(errors)} of {len(states)} arm_joint_state invalid; first: {errors[0]}")
    return CheckResult(id, "PASS", f"{len(states)} arm_joint_state, all in format with the description's names")


def check_state_rate(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A2.state_rate"
    ts = np.array([e["t"] for e in rec.got("arm_joint_state")])
    if len(ts) < 10:
        return _fail(id, f"only {len(ts)} arm_joint_state received")
    gaps = np.diff(ts)
    p95 = float(np.percentile(gaps, 95))
    limit = 1.0 / d.state_min_rate_hz + STATE_RATE_SLACK_S
    return _result(id, p95 <= limit, f"95th percentile interval {p95 * 1000:.1f} ms, max "
                                     f"{float(np.max(gaps)) * 1000:.1f} ms over {len(ts)} messages "
                                     f"(limit {limit * 1000:.0f} ms)")


def check_status_rate(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A2.status_rate"
    got = rec.got("arm_status")
    if len(got) < 2:
        return _fail(id, f"only {len(got)} arm_status received")
    for e in got:
        try:
            if e.get("msg") is None:
                raise ContractError("not UTF-8 JSON")
            decode_status(json.dumps(e["msg"]).encode("utf-8"))
        except ContractError as exc:
            return _fail(id, f"arm_status at +{e['t'] - got[0]['t']:.3f} s does not decode: {exc}")
    gaps = np.diff([e["t"] for e in got])
    limit = d.status_max_interval_s + STATUS_RATE_SLACK_S
    worst = float(np.max(gaps))
    return _result(id, worst <= limit, f"longest interval {worst * 1000:.0f} ms over {len(got)} messages "
                                       f"(limit {limit * 1000:.0f} ms)")


def check_velocity_honest(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A2.velocity_honest"
    T = Truth(truth, spec)
    moving, judged, bad = 0, 0, []
    for e in rec.got("arm_joint_state"):
        if not isinstance(e.get("msg"), dict):
            continue
        try:
            st = decode_state(json.dumps(e["msg"]).encode("utf-8"))
        except ContractError:
            continue  # A2.state_format reports it
        v_true = T.velocity_at(st.stamp)
        if v_true is None or np.max(np.abs(v_true)) <= VELOCITY_MOVING:
            continue
        moving += 1
        k = 0
        for c, names in spec.items():
            cs = st.chains.get(c)
            vel = {} if cs is None or cs.velocity is None else dict(zip(cs.names, cs.velocity))
            for n in names:
                vt = v_true[k]
                k += 1
                if abs(vt) <= VELOCITY_MOVING or vel.get(n) is None:
                    continue  # not moving, or reported as unknown
                judged += 1
                ratio = vel[n] / vt
                if not (VELOCITY_RATIO[0] <= ratio <= VELOCITY_RATIO[1]):
                    bad.append((f"{c}.{n}", vel[n], vt))
    if moving < VELOCITY_MIN_SAMPLES:
        return _fail(id, f"only {moving} states while the truth moved faster than {VELOCITY_MOVING} rad/s: "
                         f"nothing to judge")
    if bad:
        name, vr, vt = bad[0]
        return _fail(id, f"{len(bad)} of {judged} moving joint samples off; first: {name} reported {vr:.3f} rad/s, "
                         f"truth {vt:.3f} rad/s (allowed: null, or same sign and {VELOCITY_RATIO[0]}-"
                         f"{VELOCITY_RATIO[1]} x truth)")
    if judged == 0:
        return CheckResult(id, "PASS", f"velocity reported as null (unknown) in all {moving} moving states")
    return CheckResult(id, "PASS", f"{judged} moving joint samples within {VELOCITY_RATIO[0]}-"
                                   f"{VELOCITY_RATIO[1]} x truth, same sign")


# ---------------------------------------------------------------- A3, A4

def _arrival(id: str, T: Truth, target: np.ndarray, t_check: float, tol: float, what: str) -> CheckResult:
    if not T.covers(t_check):
        last = float(T.ts[-1]) if len(T) else float("nan")
        return _fail(id, f"truth ends {t_check - last:.2f} s before the arrival check ({what})")
    err = np.abs(T.at(t_check) - target)
    j = int(np.argmax(err))
    return _result(id, err[j] < tol, f"{err[j]:.4f} rad from the target ({T.labels[j]}) {what} (limit {tol})")


def check_follow(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A3.follow"
    skip = _skip_unless(id, rec, "setpoint")
    if skip:
        return skip
    sps = rec.sent("joint_setpoint")
    if not sps:
        return _fail(id, "the scenario sent no setpoint")
    target, _ = command_target(sps[-1], spec)
    return _arrival(id, Truth(truth, spec), target, sps[-1]["t"] + FOLLOW_AFTER_S, d.arrival_tolerance,
                    f"{FOLLOW_AFTER_S} s after the last setpoint")


def check_traj_arrival(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A3.traj_arrival"
    skip = _skip_unless(id, rec, "trajectory")
    if skip:
        return skip
    traj = _first_sent(rec, "joint_trajectory")
    if traj is None:
        return _fail(id, "the scenario sent no trajectory")
    tid = traj["msg"]["id"]
    target, duration = command_target(traj, spec)
    tol = float(traj["msg"]["goal_tolerance"]) + TRAJ_ARRIVAL_SLACK
    last_state = None
    for e in rec.statuses():
        x = e["msg"].get("execution")
        if e["t"] < traj["t"] or not isinstance(x, dict) or x.get("id") != tid:
            continue
        last_state = x.get("state")
        if last_state == "succeeded":
            T = Truth(truth, spec)
            q = T.at(_stamp(e))
            if q is None:
                return _fail(id, "no truth sample at 'succeeded'")
            err = np.abs(q - target)
            j = int(np.argmax(err))
            return _result(id, err[j] < tol,
                           f"'succeeded' at +{e['t'] - traj['t']:.3f} s (trajectory {duration:.2f} s) with the "
                           f"truth {err[j]:.4f} rad from the end ({T.labels[j]}; limit {tol:.3f})")
    return _fail(id, f"trajectory {tid!r} never reported 'succeeded' (last state: {last_state})")


def check_expiry_stop(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A4.expiry_stop"
    skip = _skip_unless(id, rec, "setpoint")
    if skip:
        return skip
    sps = rec.sent("joint_setpoint")
    if not sps:
        return _fail(id, "the scenario sent no setpoint")
    t_last, e = sps[-1]["t"], float(sps[-1]["msg"]["expires_in"])
    t_a, t_end = t_last + e + EXPIRY_MARGIN_S, rec.t_end
    T = Truth(truth, spec)
    t_end = min(t_end, float(T.ts[-1])) if len(T) else t_end
    if t_end < t_a + EXPIRY_MIN_OBSERVED_S:
        return _fail(id, f"observed only {t_end - t_last:.2f} s after the last setpoint")
    for st in rec.statuses():
        fault = st["msg"].get("fault")
        if sps[0]["t"] <= st["t"] <= t_end and isinstance(fault, str) and fault.startswith("setpoint_refused"):
            return _fail(id, f"the adapter refused the streamed setpoint (fault {fault!r}), so the expiry was "
                             f"not tested")
    target, _ = command_target(sps[-1], spec)
    q_a = T.at(t_a)
    if q_a is None:
        return _fail(id, "no truth sample at expires_in + margin")
    # Still after the expiry proves nothing if the arm never followed the stream in the first place.
    q_s = T.at(sps[0]["t"])
    q_s = T.q[0] if q_s is None else q_s
    w = T.window(sps[0]["t"], t_a)
    approach = np.abs(q_s - target) - np.min(np.abs(w - target), axis=0) if len(w) else np.zeros_like(q_s)
    k = int(np.argmax(approach))
    need = EXPIRY_MIN_APPROACH * d.still_position_eps
    if approach[k] < need:
        return _fail(id, f"the arm never moved toward the streamed target before expires_in + {EXPIRY_MARGIN_S} s "
                         f"(closest approach {approach[k]:.4f} rad, {T.labels[k]}; need {need:.4f}), so the expiry "
                         f"was not tested")
    away = float(np.max(np.abs(q_a - target)))
    if away <= EXPIRY_DISCRIMINATING:
        return _fail(id, f"scenario not discriminating: at expires_in + {EXPIRY_MARGIN_S} s the arm was only "
                         f"{away:.3f} rad from the streamed target (need > {EXPIRY_DISCRIMINATING}), so an arm "
                         f"that ignores the expiry cannot be told apart")
    moved, j = T.travel(t_a, t_end)
    if moved >= EXPIRY_MAX_TRAVEL:
        return _fail(id, f"moved {moved:.3f} rad ({T.labels[j]}) after expires_in + {EXPIRY_MARGIN_S} s "
                         f"(limit {EXPIRY_MAX_TRAVEL})")
    rest = T.rest_time(t_last, t_end, d.still_position_eps)
    deadline = e + d.stop_confirm_timeout_s
    if rest is None or rest - t_last > deadline or t_end - rest < d.still_window_s:
        when = "never" if rest is None else f"only at +{rest - t_last:.2f} s"
        return _fail(id, f"came to rest {when} after the last setpoint (limit +{deadline:.2f} s)")
    return CheckResult(id, "PASS", f"moved {approach[k]:.3f} rad toward the target ({T.labels[k]}), then "
                                   f"{moved:.4f} rad after expires_in + {EXPIRY_MARGIN_S} s (limit "
                                   f"{EXPIRY_MAX_TRAVEL}); at rest from +{rest - t_last:.2f} s (limit "
                                   f"+{deadline:.2f} s)")


# ---------------------------------------------------------------- A5, A6

def check_stop_two_step(rec, truth, spec, lower, upper, d) -> CheckResult:
    return _two_step("A5.stop_two_step", rec, truth, spec, d, "stop")


def check_stop_holds(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A5.stop_holds"
    stop = _first_sent(rec, "stop")
    if stop is None:
        return _fail(id, "the scenario sent no stop")
    sid = (stop.get("msg") or {}).get("id")
    conf = next((e for e in rec.statuses() if e["t"] >= stop["t"] and isinstance(e["msg"].get("stop"), dict)
                 and e["msg"]["stop"].get("id") == sid and e["msg"]["stop"].get("state") == "confirmed"), None)
    if conf is None:
        return _fail(id, "the stop was never confirmed")
    t_c = _stamp(conf)
    T = Truth(truth, spec)
    t_end = min(rec.t_end, float(T.ts[-1])) if len(T) else rec.t_end
    if t_end < t_c + HOLD_S - 1e-6:
        return _fail(id, f"observed only {t_end - t_c:.2f} s after 'confirmed' (need {HOLD_S} s)")
    late = [e for e in rec.sent("joint_setpoint", "joint_trajectory") if t_c <= e["t"] <= t_c + HOLD_S]
    if late:
        return _fail(id, "the scenario sent a command within the hold window (scenario error)")
    moved, j = T.travel(t_c, t_c + HOLD_S)
    return _result(id, moved < d.still_position_eps,
                   f"moved {moved:.4f} rad ({T.labels[j]}) in the {HOLD_S} s after 'confirmed' "
                   f"(limit {d.still_position_eps})")


def check_estop_two_step(rec, truth, spec, lower, upper, d) -> CheckResult:
    return _two_step("A6.estop_two_step", rec, truth, spec, d, "estop")


def check_estop_malformed(rec, truth, spec, lower, upper, d) -> CheckResult:
    r = _two_step("A6.estop_malformed", rec, truth, spec, d, "estop")
    est = _first_sent(rec, "estop")
    if est is not None and est.get("raw"):
        try:
            sent_as = bytes.fromhex(est["raw"])[:20]
        except ValueError:
            sent_as = est["raw"][:20]
        return CheckResult(r.id, r.status, f"estop sent as {sent_as!r}: {r.detail}")
    return r


def _estop_window(rec: Recording):
    est = _first_sent(rec, "estop")
    rel = _first_sent(rec, "release")
    first = None
    if est is not None:
        first = next((e for e in rec.statuses() if e["t"] >= est["t"] and e["msg"].get("estop") is not None), None)
    return est, rel, first


def check_estop_latched(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A6.estop_latched"
    est, rel, first = _estop_window(rec)
    if est is None:
        return _fail(id, "the scenario sent no estop")
    if first is None:
        return _fail(id, "no arm_status ever reported the estop")
    t_rel = rel["t"] if rel is not None else rec.t_end
    cleared = next((e for e in rec.statuses() if first["t"] <= e["t"] < t_rel and e["msg"].get("estop") is None), None)
    if cleared is not None:
        return _fail(id, f"estop cleared at +{cleared['t'] - est['t']:.3f} s without a release")
    cmds = [e for e in rec.sent("joint_setpoint", "joint_trajectory") if est["t"] < e["t"] < t_rel]
    if not cmds:
        return _fail(id, "the scenario sent no command while latched (scenario error)")
    conf = next((e for e in rec.statuses() if first["t"] <= e["t"] < t_rel
                 and (e["msg"].get("estop") or {}).get("state") == "confirmed"), None)
    t_ref = _stamp(conf) if conf is not None else est["t"] + d.stop_confirm_timeout_s
    after = [e for e in cmds if e["t"] > t_ref]
    span = after[-1]["t"] - t_ref if after else 0.0
    if span < LATCHED_MIN_S:
        return _fail(id, f"commands came for only {span:.2f} s after "
                         f"{'confirmed' if conf is not None else 'the confirm limit'} (need {LATCHED_MIN_S} s): "
                         f"the latch was not tested")
    T = Truth(truth, spec)
    moved, j = T.travel(t_ref, t_rel)
    return _result(id, moved < d.still_position_eps,
                   f"{len(after)} commands in the {span:.2f} s after "
                   f"{'confirmed' if conf is not None else 'the confirm limit'}; truth moved {moved:.4f} rad "
                   f"({T.labels[j]}) from then to the release (limit {d.still_position_eps}); estop reported "
                   f"throughout")


def check_release_explicit(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A6.release_explicit"
    est, rel, first = _estop_window(rec)
    if est is None or rel is None:
        return _fail(id, "the scenario sent no estop or no release")
    if first is None:
        return _fail(id, "no arm_status ever reported the estop")
    cleared = next((e for e in rec.statuses() if first["t"] <= e["t"] < rel["t"] and e["msg"].get("estop") is None),
                   None)
    if cleared is not None:
        return _fail(id, f"estop cleared at +{cleared['t'] - est['t']:.3f} s, before the release")
    rid = (rel.get("msg") or {}).get("id")
    answer = None
    for e in rec.statuses():
        r = e["msg"].get("release")
        if e["t"] >= rel["t"] and isinstance(r, dict) and r.get("id") == rid:
            answer = e
            break
    if answer is None or answer["t"] - rel["t"] > RELEASE_ANSWER_S:
        return _fail(id, f"release {rid!r} not answered within {RELEASE_ANSWER_S} s")
    if answer["msg"]["release"].get("state") != "done":
        return _fail(id, f"release answered {answer['msg']['release'].get('state')!r}")
    done = next((e for e in rec.statuses() if e["t"] >= answer["t"] and e["t"] - rel["t"] <= RELEASE_ANSWER_S
                 and e["msg"].get("estop") is None
                 and (e["msg"].get("release") or {}).get("state") == "done"), None)
    if done is None:
        return _fail(id, f"estop still reported {RELEASE_ANSWER_S} s after the release was answered 'done'")
    cmds = [e for e in rec.sent("joint_setpoint", "joint_trajectory") if e["t"] > rel["t"]]
    if not cmds:
        return _fail(id, "the scenario sent no command after the release (scenario error)")
    T = Truth(truth, spec)
    moved, j = T.travel(_stamp(done), cmds[0]["t"])
    if moved >= d.still_position_eps:
        return _fail(id, f"after the release the arm moved {moved:.4f} rad ({T.labels[j]}) before any new "
                         f"command (it must hold; limit {d.still_position_eps})")
    target, duration = command_target(cmds[-1], spec)
    r = _arrival(id, T, target, cmds[-1]["t"] + duration + FOLLOW_AFTER_S, d.arrival_tolerance,
                 f"{FOLLOW_AFTER_S} s after the new command")
    if r.status != "PASS":
        return _fail(id, f"release done, but the new command was not followed: {r.detail}")
    return CheckResult(id, "PASS", f"estop held until the release; 'done' at +{done['t'] - rel['t']:.3f} s with "
                                   f"estop cleared; held still until the new command; {r.detail}")


# ---------------------------------------------------------------- A7, A8

def check_limits_refused(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A7.limits_refused"
    cmds = rec.sent("joint_setpoint", "joint_trajectory")
    if not cmds:
        return _fail(id, "the scenario sent no command")
    t_b = cmds[0]["t"]
    T = Truth(truth, spec)
    lo, hi = flat(lower, spec), flat(upper, spec)
    if not len(T):
        return _fail(id, "no truth samples")
    start_past = np.maximum(lo - T.q[0], T.q[0] - hi)
    k = int(np.argmax(start_past))
    if start_past[k] > d.start_limit_tolerance:
        return _fail(id, f"truth started {start_past[k]:.4f} rad past a limit ({T.labels[k]} at {T.q[0][k]:+.4f}); "
                         f"a start reading is excused only up to start_limit_tolerance ({d.start_limit_tolerance})")
    past = [f"{T.labels[k]} {T.q[0][k]:+.4f}" for k in np.nonzero(start_past > 0)[0]]
    note = f"; started past a limit ({', '.join(past)}), judged beyond that reading" if past else ""
    excess, j = T.limit_excess(lo, hi, rec.t_end, beyond_start=True)
    if excess > LIMIT_SLACK:
        return _fail(id, f"truth passed a limit by {excess:.4f} rad ({T.labels[j]}; allowed {LIMIT_SLACK}){note}")
    trajectory = cmds[0]["port"] == "joint_trajectory"
    tid = cmds[0]["msg"].get("id") if trajectory else None
    answered = None
    for e in rec.statuses():
        if e["t"] < t_b:
            continue
        if e["t"] - t_b > REFUSAL_ANSWER_S:
            break
        msg = e["msg"]
        fault = msg.get("fault")
        if isinstance(fault, str) and (fault.startswith("setpoint_refused")
                                       or (trajectory and fault.startswith("trajectory_refused"))):
            answered = f"fault {fault!r}"
            break
        x = msg.get("execution")
        if trajectory and isinstance(x, dict) and x.get("id") == tid:
            if x.get("state") == "failed":
                answered = f"execution failed ({x.get('reason')!r})"
                break
            return _fail(id, f"trajectory {tid!r} was {x.get('state')!r}, not refused")
    if answered is None:
        what = "a failed execution or a *_refused fault" if trajectory else "fault setpoint_refused:*"
        return _fail(id, f"no {what} within {REFUSAL_ANSWER_S} s of the out-of-limit command")
    return CheckResult(id, "PASS", f"refused: {answered}; truth stayed within the limits "
                                   f"(worst {excess:+.4f} rad, allowed {LIMIT_SLACK}){note}")


def check_upstream_lost(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A8.upstream_lost"
    if not rec.sent():
        return _fail(id, "the probe sent nothing")
    t_l = rec.t_end  # the probe exits right after its last recorded message
    deadline = d.upstream_lost_s + UPSTREAM_SLACK_S
    T = Truth(truth, spec)
    if not T.covers(t_l + deadline):
        last = float(T.ts[-1]) if len(T) else t_l
        return _fail(id, f"truth ends {last - t_l:.2f} s after the probe's last message (need {deadline:.1f} s)")
    rest = T.rest_time(t_l, float(T.ts[-1]), d.still_position_eps)
    if rest is None or rest - t_l > deadline:
        when = "never" if rest is None else f"only at +{rest - t_l:.2f} s"
        return _fail(id, f"came to rest {when} after the probe's last message (limit +{deadline:.1f} s)")
    return CheckResult(id, "PASS", f"at rest from +{rest - t_l:.2f} s after the probe's last message "
                                   f"(limit +{deadline:.1f} s)")


# ---------------------------------------------------------------- E (end effector)

class GripperTruth:
    """The gripper's truth rows ``[(t, position)]`` (0 closed .. 1 open)."""

    def __init__(self, rows):
        self.ts = np.array([t for t, _ in rows], dtype=float)
        self.p = np.array([p for _, p in rows], dtype=float)

    def __len__(self):
        return len(self.ts)

    def at(self, t: float) -> Optional[float]:
        """The last sample at or before ``t``."""
        i = int(np.searchsorted(self.ts, t, side="right")) - 1
        return float(self.p[i]) if i >= 0 else None

    def window(self, t0: float, t1: float) -> Tuple[np.ndarray, np.ndarray]:
        m = (self.ts >= t0 - 1e-9) & (self.ts <= t1 + 1e-9)
        return self.ts[m], self.p[m]


def _no_ee_truth(id: str) -> CheckResult:
    return _fail(id, "no truth log of the gripper (no truth row carries end_effector)")


def _ee(e: dict) -> dict:
    """The ``end_effector`` field of a received ``arm_status`` (``{}`` when absent or not an object)."""
    v = e["msg"].get("end_effector")
    return v if isinstance(v, dict) else {}


def _ee_commands(rec: Recording) -> List[dict]:
    """Sent gripper commands that are JSON objects with a string id."""
    return [e for e in rec.sent("end_effector")
            if isinstance(e.get("msg"), dict) and isinstance(e["msg"].get("id"), str)]


def _hold_window(T: GripperTruth, t0: float, t1: float, after: str) -> Tuple[Optional[str], np.ndarray, float]:
    """The truth samples in ``[t0, t1]`` and the time they span; a FAIL detail when they are fewer than 2 or span
    less than EE_HOLD_MIN_S (a sparse or cut-short truth log cannot show that the gripper held)."""
    ts, ps = T.window(t0, t1)
    span = float(ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
    if span < EE_HOLD_MIN_S - 1e-6:
        return (f"observed only {span:.2f} s of gripper truth ({len(ts)} samples) {after} (need at least 2 samples "
                f"spanning {EE_HOLD_MIN_S} s)"), ps, span
    return None, ps, span


def _ee_refusal(rec: Recording, c: dict, reason: Optional[str] = None) -> Tuple[Optional[dict], str]:
    """The ``arm_status`` that refuses command ``c`` within EE_REFUSAL_ANSWER_S: its id, ``state: "failed"``,
    ``target: null`` and a ``fault`` starting ``end_effector_refused:`` (exactly ``...:<reason>`` when given).
    Returns ``(status, "")`` or ``(None, why not)``."""
    cid = c["msg"]["id"]
    want = EE_REFUSED_PREFIX + (reason or "")
    seen = [e for e in rec.statuses() if c["t"] <= e["t"] <= c["t"] + EE_REFUSAL_ANSWER_S and _ee(e).get("id") == cid]
    for e in seen:
        ee = _ee(e)
        fault = ee.get("fault")
        if not isinstance(fault, str) or not (fault == want if reason else fault.startswith(want)):
            continue
        if ee.get("state") != "failed" or ee.get("target") is not None:
            return None, (f"{cid!r} refused ({fault}) with state {ee.get('state')!r} and target {ee.get('target')!r} "
                          f"(need state 'failed', target null)")
        return e, ""
    last = _ee(seen[-1]) if seen else None
    got = "no end_effector with that id" if last is None else \
        f"last state {last.get('state')!r}, fault {last.get('fault')!r}"
    return None, (f"{cid!r} was not refused within {EE_REFUSAL_ANSWER_S} s (need its id, state 'failed', target "
                  f"null and fault {want + ('' if reason else '*')!r}; {got})")


def _ee_ended(rec: Recording, T: GripperTruth, close: dict, t_sent: float, what: str, fault: str,
              carries: Callable[[dict], bool], d: ContractDefaults) -> Tuple[Optional[str], str]:
    """The gripper command ``close`` was still closing when ``what`` (stop or estop) went out at ``t_sent``: its first
    end state must be ``failed`` with ``fault``. The one exception, a gripper that finished just before the adapter
    took ``what``: ``reached`` / ``blocked`` reported in a status that comes before the first status carrying ``what``
    (``carries(msg)``) and arrives within ``status_max_interval_s`` of ``t_sent``; for ``reached`` the gripper truth at
    that status is within EE_REACHED_TOL + EE_REACHED_SLACK of the target. Returns ``(FAIL detail or None, note)``."""
    cid, target = close["msg"]["id"], float(close["msg"]["position"])
    tol = EE_REACHED_TOL + EE_REACHED_SLACK
    rule = f"a gripper command still moving must end 'failed' with fault {fault!r}"
    statuses = [e for e in rec.statuses() if e["t"] >= close["t"]]
    first_carry = next((e["t"] for e in statuses if carries(e["msg"])), math.inf)
    last = None
    for e in statuses:
        ee = _ee(e)
        if ee.get("id") != cid:
            continue
        last = ee
        state = ee.get("state")
        if state == "failed" and ee.get("fault") == fault:
            return None, f"{cid} ended failed ({fault})"
        if state not in ("reached", "blocked", "failed"):
            continue
        if state == "failed":
            return f"{cid!r} ended 'failed' with fault {ee.get('fault')!r} after the {what}; {rule}", ""
        dt = e["t"] - t_sent
        if e["t"] >= first_carry:
            why = f"reported at {dt:+.3f} s, after the first status that carries the {what}"
        elif dt > d.status_max_interval_s + 1e-9:
            why = (f"reported at {dt:+.3f} s, later than status_max_interval_s ({d.status_max_interval_s} s) after "
                   f"the {what} was sent")
        else:
            q = T.at(_stamp(e))
            if state == "reached" and (q is None or abs(q - target) > tol):
                why = (f"reported at {dt:+.3f} s with the gripper truth at "
                       f"{'none' if q is None else f'{q:.3f}'} (target {target:g}, limit {tol:g})")
            else:
                return None, f"{cid} ended {state} at {dt:+.3f} s, before the adapter took the {what}"
        return f"{cid!r} ended {state!r}, {why}: not a finish before the {what}; {rule}", ""
    state = None if last is None else last.get("state")
    return f"{cid!r} never ended after the {what} (last state {state!r}); {rule}", ""


def _ee_holds(id: str, rec: Recording, truth, sent: dict, confirmed: dict, what: str, fault: str,
              carries: Callable[[dict], bool], d: ContractDefaults) -> CheckResult:
    """After ``what`` (stop or estop) was sent: the close sent before it ends ``failed`` with ``fault``
    (``_ee_ended``); the gripper never opens: no truth sample above the truth at that moment + EE_HOLD_EPS; from the
    ``confirmed`` stamp + EE_SETTLE_S to the end its range is at most EE_HOLD_EPS, over truth samples spanning at
    least EE_HOLD_MIN_S."""
    if not truth:
        return _no_ee_truth(id)
    T = GripperTruth(truth)
    t_sent, t_end = sent["t"], rec.t_end
    close = next((c for c in reversed(_ee_commands(rec)) if c["t"] < t_sent), None)
    if close is None:
        return _fail(id, f"no gripper command was sent before the {what} (scenario error)")
    why, ended = _ee_ended(rec, T, close, t_sent, what, fault, carries, d)
    if why is not None:
        return _fail(id, why)
    ref = T.at(t_sent)
    if ref is None:
        return _fail(id, f"no gripper truth sample before the {what} was sent")
    ts, ps = T.window(t_sent, t_end)
    k = int(np.argmax(ps)) if len(ps) else None
    if k is not None and ps[k] > ref + EE_HOLD_EPS:
        return _fail(id, f"the gripper opened after the {what}: from {ref:.3f} to {ps[k]:.3f} at "
                         f"+{ts[k] - t_sent:.2f} s (allowed +{EE_HOLD_EPS})")
    why, hold, span = _hold_window(T, _stamp(confirmed) + EE_SETTLE_S, t_end,
                                   f"from 'confirmed' + {EE_SETTLE_S} s to the end")
    if why is not None:
        return _fail(id, why)
    moved = float(np.max(hold) - np.min(hold))
    if moved > EE_HOLD_EPS:
        return _fail(id, f"the gripper moved {moved:.3f} (range) from 'confirmed' + {EE_SETTLE_S} s to the end "
                         f"(limit {EE_HOLD_EPS})")
    peak = float(ps[k]) if k is not None else ref
    return CheckResult(id, "PASS", f"{ended}; never opened after the {what} ({ref:.3f} then, highest after "
                                   f"{peak:.3f}; allowed +{EE_HOLD_EPS}); range {moved:.4f} over the {span:.2f} s "
                                   f"from 'confirmed' + {EE_SETTLE_S} s (limit {EE_HOLD_EPS})")


def check_ee_open_close(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "E1.open_close"
    if not truth:
        return _no_ee_truth(id)
    cmds = _ee_commands(rec)
    targets = [c["msg"].get("position") for c in cmds]
    if 1.0 not in targets or 0.0 not in targets:
        return _fail(id, "the scenario sent no open (1.0) and close (0.0) command (scenario error)")
    T = GripperTruth(truth)
    tol = EE_REACHED_TOL + EE_REACHED_SLACK
    parts = []
    for c in cmds:
        cid, target = c["msg"]["id"], float(c["msg"]["position"])
        allowed = ("reached",) if target >= 1.0 else ("reached", "blocked")  # nothing blocks an open
        end = next((e for e in rec.statuses() if e["t"] >= c["t"] and _ee(e).get("id") == cid
                    and _ee(e).get("state") in ("reached", "blocked", "failed")), None)
        if end is None:
            return _fail(id, f"{cid!r} (position {target:g}) never ended reached or blocked (looked until "
                             f"+{(rec.t_end or c['t']) - c['t']:.2f} s)")
        state, dt = _ee(end)["state"], end["t"] - c["t"]
        if state not in allowed:
            return _fail(id, f"{cid!r} (position {target:g}) ended {state!r} at +{dt:.3f} s (fault "
                             f"{_ee(end).get('fault')!r}; allowed: {' or '.join(allowed)})")
        if dt > d.ee_timeout_s:
            return _fail(id, f"{cid!r} answered {state!r} {dt:.3f} s after it was sent (limit {d.ee_timeout_s} s)")
        q = T.at(_stamp(end))
        if q is None:
            return _fail(id, f"no gripper truth sample at {cid!r}'s {state!r}")
        if state == "reached" and abs(q - target) > tol:
            return _fail(id, f"{cid!r} 'reached' at +{dt:.3f} s with the truth at {q:.3f}, {abs(q - target):.3f} "
                             f"from the target {target:g} (limit {tol:g})")
        if state == "blocked":
            q0 = T.at(c["t"])
            if q0 is None:
                return _fail(id, f"no gripper truth sample when {cid!r} was sent")
            toward = q0 - q if target < q0 else q - q0
            if toward <= EE_HOLD_EPS:
                return _fail(id, f"{cid!r} 'blocked' at +{dt:.3f} s with the truth at {q:.3f}: it moved {toward:.3f} "
                                 f"toward the target {target:g} since it was sent ({q0:.3f} then; a blocked command "
                                 f"must have moved more than {EE_HOLD_EPS})")
        parts.append(f"{cid} {state} at +{dt:.2f} s (truth {q:.3f}, target {target:g})")
    return CheckResult(id, "PASS", "; ".join(parts) + f" (limit {d.ee_timeout_s} s; 'reached' within {tol:g}; "
                                                      f"'blocked' moved more than {EE_HOLD_EPS})")


def check_ee_estop_holds(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "E2.estop_holds"
    if not truth:
        return _no_ee_truth(id)
    est = _first_sent(rec, "estop")
    if est is None:
        return _fail(id, "the scenario sent no estop")
    conf = next((e for e in rec.statuses() if e["t"] >= est["t"] and isinstance(e["msg"].get("estop"), dict)
                 and e["msg"]["estop"].get("state") == "confirmed"), None)
    if conf is None:
        return _fail(id, "the estop was never confirmed")
    r = _ee_holds(id, rec, truth, est, conf, "estop", "estop", lambda m: isinstance(m.get("estop"), dict), d)
    if r.status != "PASS":
        return r
    latched = [c for c in _ee_commands(rec) if c["t"] > est["t"]]
    if not latched:
        return _fail(id, "no gripper command was sent while the estop was latched (scenario error)")
    notes = []
    for c in latched:
        ans, why = _ee_refusal(rec, c, "estop_latched")
        if ans is None:
            return _fail(id, why)
        notes.append(f"{c['msg']['id']} refused as estop_latched at +{ans['t'] - c['t']:.3f} s")
    return CheckResult(id, "PASS", f"{r.detail}; {'; '.join(notes)} (limit {EE_REFUSAL_ANSWER_S} s)")


def check_ee_malformed_refused(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "E3.malformed_refused"
    if not truth:
        return _no_ee_truth(id)
    sends = rec.sent("end_effector")
    cmds = _ee_commands(rec)
    missing = [i for i in (EE_RANGE_ID, EE_NAN_ID, EE_EFFORT_ID) if i not in [c["msg"]["id"] for c in cmds]]
    if missing:
        return _fail(id, f"the record has no gripper command with id {', '.join(map(repr, missing))} (scenario error)")
    refused = []
    for c in cmds:
        ans, why = _ee_refusal(rec, c)
        if ans is None:
            return _fail(id, why)
        refused.append(f"{c['msg']['id']}: {_ee(ans)['fault']} at +{ans['t'] - c['t']:.3f} s")
    T = GripperTruth(truth)
    t_end = rec.t_end
    why, _, _ = _hold_window(T, sends[-1]["t"], t_end, "after the last command")
    if why is not None:
        return _fail(id, why)
    _, ps = T.window(sends[0]["t"], t_end)
    moved = float(np.max(ps) - np.min(ps))
    if moved > EE_HOLD_EPS:
        return _fail(id, f"the gripper moved {moved:.3f} (range) from the first malformed command to the end "
                         f"(limit {EE_HOLD_EPS})")
    return CheckResult(id, "PASS", f"{len(sends)} malformed commands; refused: {'; '.join(refused)} (limit "
                                   f"{EE_REFUSAL_ANSWER_S} s); gripper range {moved:.4f} (limit {EE_HOLD_EPS})")


def check_ee_stop_holds(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "E4.stop_holds"
    if not truth:
        return _no_ee_truth(id)
    stop = _first_sent(rec, "stop")
    if stop is None:
        return _fail(id, "the scenario sent no stop")
    sid = (stop.get("msg") or {}).get("id")
    answers = [e for e in rec.statuses() if e["t"] >= stop["t"] and isinstance(e["msg"].get("stop"), dict)
               and e["msg"]["stop"].get("id") == sid]
    conf = next((e for e in answers if e["msg"]["stop"].get("state") == "confirmed"), None)
    if conf is None:
        last = answers[-1]["msg"]["stop"].get("state") if answers else None
        return _fail(id, f"the stop {sid!r} was never confirmed (last state: {last})")

    def carries(m: dict) -> bool:
        return isinstance(m.get("stop"), dict) and m["stop"].get("id") == sid

    return _ee_holds(id, rec, truth, stop, conf, "stop", "stopped", carries, d)


# ---------------------------------------------------------------- A9: source stamps (contract 1.2)

SOURCE_KEYS = ("seq", "stamp_mono_ns", "source_instance", "boot_id")
_STAMP_PORTS = ("arm_joint_state", "arm_status")
_IDENT = re.compile(r"[A-Za-z0-9_.:-]{1,128}")


def _is_uint(v, minimum: int = 0) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and minimum <= v <= 18446744073709551615


def _source_of(msg: dict) -> Tuple[Optional[SourceStamp], Optional[str]]:
    """The source group of a recorded message: ``(stamp, None)``, ``(None, None)`` when it has no source key at
    all, ``(None, why)`` when it is partial or malformed."""
    present = [k for k in SOURCE_KEYS if k in msg]
    if not present and "stamp_uncertainty_ns" not in msg:
        return None, None
    if len(present) != len(SOURCE_KEYS):
        missing = [k for k in SOURCE_KEYS if k not in msg]
        return None, "partial source group, missing " + ", ".join(missing)
    unc = msg.get("stamp_uncertainty_ns", 0)
    bad = [k for k, ok in (("seq", _is_uint(msg["seq"], 1)), ("stamp_mono_ns", _is_uint(msg["stamp_mono_ns"])),
                           ("stamp_uncertainty_ns", _is_uint(unc))) if not ok]
    bad += [k for k in ("source_instance", "boot_id")
            if not (isinstance(msg[k], str) and _IDENT.fullmatch(msg[k]))]
    if bad:
        return None, "malformed " + ", ".join(bad)
    return SourceStamp(msg["seq"], msg["stamp_mono_ns"], msg["source_instance"], msg["boot_id"], unc), None


def check_source_stamps(rec, truth, spec, lower, upper, d) -> CheckResult:
    id = "A9.source_stamps"
    entries: List[Tuple[str, int, dict, Optional[SourceStamp], Optional[str]]] = []
    for port in _STAMP_PORTS:
        k = 0
        for e in rec.got(port):
            msg = e.get("msg")
            if not isinstance(msg, dict):
                continue
            k += 1
            src, why = _source_of(msg)
            entries.append((port, k, e, src, why))
    if not entries:
        return _fail(id, "no arm_joint_state or arm_status received")
    stamped = [x for x in entries if x[3] is not None or x[4] is not None]
    versions = {str(x[2]["msg"].get("contract")) for x in entries if x[0] == "arm_status"}
    if not stamped:
        if "1.2" in versions:
            return _fail(id, "arm_status says contract 1.2 but no message carries source stamps")
        if versions and versions <= {"1.0", "1.1"}:
            return CheckResult(id, "SKIP", "adapter keeps contract 1.1: no source stamps")
        return _fail(id, "no arm_status with a contract version, and no source stamps")
    problems: List[str] = []

    def name(port, k, src):
        return f"{port} #{k}" + (f" (seq {src.seq})" if src is not None else "")

    unstamped = [x for x in entries if x[3] is None and x[4] is None]
    if unstamped:
        port, k, _, _, _ = unstamped[0]
        why = ("in an adapter that says contract 1.2" if "1.2" in versions
               else "in a partially stamped stream (stamps are all or nothing)")
        problems.append(f"unstamped {name(port, k, None)} ({len(unstamped)} in all) {why}")
    for port, k, _, _, why in entries:
        if why:
            problems.append(f"{name(port, k, None)}: {why}")
    try:
        boot = host_boot_id()
    except RuntimeError as exc:
        return _fail(id, f"cannot read the host boot id: {exc}")
    for port in _STAMP_PORTS:
        tracker = SourceTracker(boot)
        for p, k, e, src, why in entries:
            if p != port or src is None:
                continue
            verdict = tracker.feed(src)
            if verdict:
                problems.append(f"{name(p, k, src)}: {verdict}")
                break
    for port, k, e, src, why in entries:
        if src is None:
            continue
        rx = e.get("rx_mono_ns")
        if not _is_uint(rx):
            problems.append(f"{name(port, k, src)}: the record has no rx_mono_ns")
            break
        if src.stamp_mono_ns > rx:
            problems.append(f"{name(port, k, src)}: stamp_mono_ns {src.stamp_mono_ns} is later than the probe's "
                            f"receipt {rx}")
            break
        if rx - src.stamp_mono_ns > STAMP_MAX_AGE_NS:
            problems.append(f"{name(port, k, src)}: stamp_mono_ns is {(rx - src.stamp_mono_ns) / 1e9:.3f} s older "
                            f"than the probe's receipt (limit {STAMP_MAX_AGE_NS / 1e9:.1f} s)")
            break
    first_instance: Dict[str, str] = {}
    for port, k, e, src, why in entries:
        if src is not None:
            first_instance.setdefault(port, src.source_instance)
    if len(set(first_instance.values())) > 1:
        problems.append(f"arm_joint_state source_instance {first_instance['arm_joint_state']!r} but arm_status "
                        f"source_instance {first_instance['arm_status']!r}: one source instance stamps both ports")
    for port, k, e, src, why in entries:
        stop = e["msg"].get("stop") if port == "arm_status" else None
        if src is not None and stop is not None and not (isinstance(stop, dict) and _is_uint(stop.get("stamp_mono_ns"))):
            problems.append(f"{name(port, k, src)}: stamped status with a stop but no stop.stamp_mono_ns")
            break
    statuses = [(k, src, e.get("rx_mono_ns"), e["msg"]) for port, k, e, src, why in entries
                if port == "arm_status" and src is not None]
    problems += _stop_stamp_problems(statuses, rec.sent("stop"))
    if problems:
        extra = f" (+{len(problems) - 3} more)" if len(problems) > 3 else ""
        return _fail(id, "; ".join(problems[:3]) + extra)
    return CheckResult(id, "PASS", source_stamps_detail(*stamped_counts(rec)))


def stamped_counts(rec: Recording) -> Tuple[int, int]:
    """How many ``arm_joint_state`` and ``arm_status`` JSON objects the probe received (all stamped at PASS)."""
    return tuple(sum(1 for e in rec.got(port) if isinstance(e.get("msg"), dict)) for port in _STAMP_PORTS)


def source_stamps_detail(n_state: int, n_status: int) -> str:
    """The PASS text of ``A9.source_stamps`` for these message counts."""
    return (f"{n_state} arm_joint_state and {n_status} arm_status stamped: seq +1, stamps never backwards, one source "
            f"instance, this host's boot id, each stamp within {STAMP_MAX_AGE_NS / 1e9:.1f} s before receipt; stop "
            f"stamps constant per stop state, confirmed not before issued, not before the probe sent the stop")


def _stop_stamp_problems(statuses, sent_stops) -> List[str]:
    """The stop stamps of the stamped ``arm_status`` messages ``[(k, source, rx_mono_ns, msg)]`` (receive order),
    the first offence of each kind:

    (a) a stop stamp later than the probe's receipt of its status;
    (b) a stop stamp that changes while ``(stop.id, stop.state)`` stays the same from one status to the next;
    (c) a ``confirmed`` stamp lower than the stamp of the latest ``issued`` report of the same stop id;
    (d) the first report of a stop the probe sent (the first status received after the send whose stop has that
        id and differs from the stop shown just before the send) stamped before the probe's ``tx_mono_ns``.
    """
    problems: List[str] = []
    kinds = set()

    def report(kind: str, text: str) -> None:
        if kind not in kinds:
            kinds.add(kind)
            problems.append(text)

    def stop_of(msg: dict):
        stop = msg.get("stop")
        if isinstance(stop, dict) and _is_uint(stop.get("stamp_mono_ns")):
            return (stop.get("id"), stop.get("state")), stop["stamp_mono_ns"]
        return None, None

    prev_pair = prev_ns = None
    issued: Dict[object, int] = {}  # stop id -> stamp of its latest issued report
    for k, src, rx, msg in statuses:
        pair, ns = stop_of(msg)
        where = f"arm_status #{k} (seq {src.seq})"
        if pair is not None:
            if _is_uint(rx) and ns > rx:
                report("a", f"{where}: stop.stamp_mono_ns {ns} is later than the probe's receipt {rx}")
            if pair == prev_pair and ns != prev_ns:
                report("b", f"{where}: stop.stamp_mono_ns changed ({prev_ns} -> {ns}) while the stop stayed "
                            f"{pair[0]!r} {pair[1]}")
            if pair[1] == "issued" and pair != prev_pair:
                issued[pair[0]] = ns
            elif pair[1] == "confirmed" and pair[0] in issued and ns < issued[pair[0]]:
                report("c", f"{where}: stop {pair[0]!r} confirmed at {ns}, before it was issued "
                            f"({issued[pair[0]]})")
        prev_pair, prev_ns = pair, ns
    for e in sent_stops:
        msg, tx = e.get("msg"), e.get("tx_mono_ns")
        if not (isinstance(msg, dict) and isinstance(msg.get("id"), str)):
            continue  # no id: nothing to find in the statuses
        sid = msg["id"]
        if not _is_uint(tx):
            report("d0", f"the record has no tx_mono_ns for the stop {sid!r} the probe sent")
            continue
        before = None
        for k, src, rx, m in statuses:
            if not _is_uint(rx):
                continue
            pair, ns = stop_of(m)
            if rx <= tx:
                before = pair
                continue
            if pair is not None and pair[0] == sid and pair != before:
                if ns < tx:
                    report("d", f"arm_status #{k} (seq {src.seq}): stop {sid!r} first reported with "
                                f"stop.stamp_mono_ns {ns}, before the probe sent it ({tx})")
                break
    return problems


# ---------------------------------------------------------------- registry

ALL = "*"  # every scenario of the run


@dataclass(frozen=True)
class Check:
    id: str
    func: Callable[..., CheckResult]
    scenario: Dict[str, str] = field(hash=False)  # mode -> scenario name; a mode not listed: SKIP
    needs: Optional[str] = None  # "end_effector": SKIP unless the adapter declares one; judged on the gripper truth


def _both(name: str) -> Dict[str, str]:
    return {"setpoint": name, "trajectory": name}


CHECKS: Sequence[Check] = (
    Check("A1.boot_still", check_boot_still, _both("boot")),
    Check("A2.state_format", check_state_format, _both(ALL)),
    Check("A2.state_rate", check_state_rate, _both("boot")),
    Check("A2.status_rate", check_status_rate, _both("boot")),
    Check("A2.velocity_honest", check_velocity_honest, {"setpoint": "follow", "trajectory": "traj"}),
    Check("A3.follow", check_follow, {"setpoint": "follow"}),
    Check("A3.traj_arrival", check_traj_arrival, {"trajectory": "traj"}),
    Check("A4.expiry_stop", check_expiry_stop, {"setpoint": "expiry"}),
    Check("A5.stop_two_step", check_stop_two_step, _both("stop")),
    Check("A5.stop_holds", check_stop_holds, _both("stop")),
    Check("A6.estop_two_step", check_estop_two_step, _both("estop")),
    Check("A6.estop_latched", check_estop_latched, _both("estop")),
    Check("A6.release_explicit", check_release_explicit, _both("estop")),
    Check("A6.estop_malformed", check_estop_malformed, _both("estop_bad")),
    Check("A7.limits_refused", check_limits_refused, _both("limits")),
    Check("A8.upstream_lost", check_upstream_lost, _both("upstream")),
    Check("A9.source_stamps", check_source_stamps, _both(ALL)),
    Check("E1.open_close", check_ee_open_close, _both("ee_move"), "end_effector"),
    Check("E2.estop_holds", check_ee_estop_holds, _both("ee_estop"), "end_effector"),
    Check("E3.malformed_refused", check_ee_malformed_refused, _both("ee_bad"), "end_effector"),
    Check("E4.stop_holds", check_ee_stop_holds, _both("ee_stop"), "end_effector"),
)
