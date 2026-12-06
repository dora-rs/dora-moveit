"""The probe's scenarios: scripts of timed sends and "wait for a status" steps.

A script is a list of actions run in order. ``Send(t, port, payload)`` goes out when ``t`` seconds have passed
since the anchor; the anchor is the script's start (the first ``arm_joint_state`` the probe receives) and moves to
the end of every ``WaitStatus``. ``WaitStatus(pred, timeout)`` waits until a received ``arm_status`` (the latest one
counts) satisfies ``pred``, or ``timeout`` s. ``End(t)``: the probe stops at anchor + ``t`` and exits, which closes
the adapter's inputs; the observation ends there. In ``upstream`` that exit is the event under test.

A payload is a message dict (sent as JSON; a setpoint's ``seq`` is filled in by the probe), raw bytes (sent as
they are), or a function of the ``Ctx`` (the latest measured position) giving either.

Motion starts from the measured position, moved ``LIMIT_MARGIN`` inside the limits when it reads past one (an arm
resting on a hard stop), so no command but the ``limits`` scenario's is outside the limits. ``offset_target``
moves each joint 20 % of its range toward the middle of the range, but at most ``OFFSET_CAP_RAD`` (0.5 rad) from
where it starts, clipped into the limits (``toward_middle``; L2 uses the same rule and ``far_point``); a smooth
(minimum-jerk) ramp takes it there no faster than ``RAMP_SPEED_FRACTION`` of the description's joint velocity,
and in at least ``RAMP_MIN_S``.

The ``ee_*`` scenarios (``EE_SCENARIOS``) command only the gripper (input ``end_effector``) and leave the arm where it
is; the runner adds them when the adapter declares a gripper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from dora_moveit.controller.messages import ContractDefaults

START = 0.1                 # s from the first state to the first command
SP_DT = 0.02                # setpoint stream period (50 Hz)
OFFSET_FRACTION = 0.2       # of the joint range
OFFSET_CAP_RAD = 0.5        # but no joint moves more than this from its start (a +-2 pi joint would move 2.5 rad)
FAR_FRACTION = 0.25         # L2.stop's far point: the 25 % / 75 % point of the range, whichever is farther
FAR_CAP_RAD = 1.0           # but no joint moves more than this from its start toward it
LIMIT_MARGIN = 0.01         # targets stay this far inside the limits (rad)
RAMP_MIN_S = 1.2
RAMP_SPEED_FRACTION = 0.8   # peak ramp speed / description velocity
MIN_JERK_PEAK = 1.875       # peak speed of a minimum-jerk ramp / average speed
TRAJ_POINTS = 20
BOOT_LISTEN_S = 3.0
FOLLOW_STREAM_S = 1.5
EXPIRY_STREAM_S = 0.3
# A4.expiry_stop's step per joint =
#     velocity * (EXPIRY_STREAM_S + setpoint_expiry_s + EXPIRY_MARGIN_S) + EXPIRY_DISCRIMINATING_RAD + EXPIRY_EXTRA_RAD
# toward the middle, then clipped into the limits (OFFSET_FRACTION * range where the description has no velocity).
# A conforming arm covers at most velocity * (that window) before the check looks, so it is still more than
# EXPIRY_DISCRIMINATING_RAD from the target; a larger step would only drive an arm that ignores the expiry farther.
EXPIRY_MARGIN_S = 0.1           # = checks.EXPIRY_MARGIN_S (the judge looks this long after expires_in)
EXPIRY_DISCRIMINATING_RAD = 0.1  # = checks.EXPIRY_DISCRIMINATING (the arm must still be this far from the target)
EXPIRY_EXTRA_RAD = 0.05         # slack on top of that
PRE_CONFIRM_S = 0.2         # commands keep coming this long after the estop, before waiting for confirmed
LATCH_S = 1.0               # commands keep coming this long after the estop is confirmed
RELEASE_STEP = 0.1          # the command after the release moves each joint this far (rad), toward the middle
RELEASE_CMD_S = 0.5
LIMIT_EXCESS = 0.1          # the out-of-limit command passes the limit by this (rad)
UPSTREAM_TRAJ_MARGIN_S = 1.0  # trajectory mode: the trajectory's second half lasts upstream_lost_s + this
OBSERVE_AFTER_S = 1.2       # after the last command, before End, where a check looks 1.0 s later
EE_MID_S = 0.15             # the estop or stop goes out this long after the gripper's close command
EE_OBSERVE_S = 1.0          # gripper scenarios: observed this long after the last command or answer
EE_BAD_DT = 0.3             # between the malformed gripper commands

STOP_ID = "l1_stop"
RELEASE_ID = "l1_release"
ESTOP_REASON = "l1_estop"
MALFORMED_ESTOP = b"not json"
TRAJ_ID = "l1_traj"
MOTION_ID = "l1_motion"
LATCHED_ID = "l1_latched"
AFTER_RELEASE_ID = "l1_after_release"
LIMITS_ID = "l1_limits"
EE_OPEN_ID = "l1_ee_open"
EE_CLOSE_ID = "l1_ee_close"
EE_LATCHED_ID = "l1_ee_latched"
EE_RANGE_ID = "l1_ee_range"
EE_NAN_ID = "l1_ee_nan"
EE_EFFORT_ID = "l1_ee_effort"
EE_STOP_ID = "l1_ee_stop"
EE_NAN_COMMAND = b'{"id":"' + EE_NAN_ID.encode() + b'","position":NaN,"effort":null}'  # sent as these bytes
EE_NOT_JSON = b"not json"

Payload = Union[dict, bytes, Callable[["Ctx"], Union[dict, bytes]]]


@dataclass
class Send:
    t: float
    port: str
    payload: Payload


@dataclass
class WaitStatus:
    pred: Callable[[dict], bool]
    timeout: float
    label: str = ""


@dataclass
class End:
    t: float


Action = Union[Send, WaitStatus, End]


@dataclass
class Ctx:
    q: np.ndarray                                   # latest measured position (flat, description order)
    memo: Dict[str, Any] = field(default_factory=dict)

    def once(self, key: str, fn: Callable[[], Any]) -> Any:
        if key not in self.memo:
            self.memo[key] = fn()
        return self.memo[key]


@dataclass
class Arm:
    """The description's joints, flattened in description order (chains in order, joints in order)."""

    spec: Dict[str, Tuple[str, ...]]
    lower: np.ndarray
    upper: np.ndarray
    velocity: np.ndarray

    @classmethod
    def from_description(cls, desc) -> "Arm":
        spec = {c.name: tuple(j.name for j in c.joints) for c in desc.chains}
        joints = [j for c in desc.chains for j in c.joints]
        return cls(spec, np.array([j.lower for j in joints], dtype=float),
                   np.array([j.upper for j in joints], dtype=float),
                   np.array([j.velocity for j in joints], dtype=float))

    def clip(self, q: np.ndarray) -> np.ndarray:
        """``q`` moved LIMIT_MARGIN inside the limits (an arm resting on a hard stop may read past a limit)."""
        return np.clip(np.asarray(q, dtype=float), self.lower + LIMIT_MARGIN, self.upper - LIMIT_MARGIN)

    def split(self, q: np.ndarray) -> Dict[str, List[float]]:
        out, k = {}, 0
        for c, names in self.spec.items():
            out[c] = [float(x) for x in q[k:k + len(names)]]
            k += len(names)
        return out

    def from_state(self, msg: dict) -> np.ndarray:
        """Flat position from an ``arm_joint_state`` dict, matched by name (KeyError/TypeError if it does not fit)."""
        out = []
        for c, names in self.spec.items():
            ch = msg["chains"][c]
            by_name = dict(zip(ch["names"], ch["position"]))
            out.extend(float(by_name[n]) for n in names)
        return np.array(out)


# ---------------------------------------------------------------- messages

def setpoint_msg(arm: Arm, q: np.ndarray, expires_in: float) -> dict:
    return {"seq": 0, "expires_in": float(expires_in),
            "chains": {c: {"names": list(arm.spec[c]), "position": v} for c, v in arm.split(q).items()}}


def trajectory_msg(arm: Arm, id: str, times: Sequence[float], qs: Sequence[np.ndarray], d: ContractDefaults) -> dict:
    return {"id": id, "timing": "exact", "goal_tolerance": d.arrival_tolerance,
            "goal_time_tolerance": d.arrival_timeout_s,
            "chains": {c: list(names) for c, names in arm.spec.items()},
            "points": [{"t": round(float(t), 6), "chains": arm.split(q)} for t, q in zip(times, qs)]}


def ee_msg(id: str, position: float, effort: Optional[float] = None) -> dict:
    return {"id": id, "position": position, "effort": effort}


def status_pred(field_name: str, states: Tuple[str, ...], id: Optional[str] = None) -> Callable[[dict], bool]:
    def pred(msg: dict) -> bool:
        v = msg.get(field_name) if isinstance(msg, dict) else None
        return isinstance(v, dict) and v.get("state") in states and (id is None or v.get("id") == id)
    return pred


# ---------------------------------------------------------------- motion

def toward_middle(q, lower, upper, fraction: float = OFFSET_FRACTION, cap: float = OFFSET_CAP_RAD) -> np.ndarray:
    """The shared target rule (L1 ramps, L2 reach / estop / release): each joint moves ``fraction`` of its range
    toward the middle of the range, by at most ``cap`` rad, then is clipped LIMIT_MARGIN inside the limits."""
    q, lower, upper = (np.asarray(x, dtype=float) for x in (q, lower, upper))
    direction = np.where(q <= (lower + upper) / 2, 1.0, -1.0)
    delta = np.clip(direction * fraction * (upper - lower), -cap, cap)
    return np.clip(q + delta, lower + LIMIT_MARGIN, upper - LIMIT_MARGIN)


def far_point(q, lower, upper, fraction: float = FAR_FRACTION, cap: float = FAR_CAP_RAD) -> np.ndarray:
    """L2.stop's target: toward the 25 % or 75 % point of the range (whichever is farther from ``q``), each joint
    moving by at most ``cap`` rad from ``q``; inside the limits."""
    q, lower, upper = (np.asarray(x, dtype=float) for x in (q, lower, upper))
    rng = upper - lower
    full = np.where(q <= (lower + upper) / 2, lower + (1 - fraction) * rng, lower + fraction * rng)
    return np.clip(q + np.clip(full - q, -cap, cap), lower + LIMIT_MARGIN, upper - LIMIT_MARGIN)


def offset_target(arm: Arm, q0: np.ndarray) -> np.ndarray:
    return toward_middle(q0, arm.lower, arm.upper)


def ramp_time(arm: Arm, q0: np.ndarray, q1: np.ndarray) -> float:
    need = MIN_JERK_PEAK * np.abs(q1 - q0) / (RAMP_SPEED_FRACTION * arm.velocity)
    return float(max(RAMP_MIN_S, np.max(need) if len(need) else 0.0))


def min_jerk(q0: np.ndarray, q1: np.ndarray, T: float, t: float) -> np.ndarray:
    s = min(max(t / T, 0.0), 1.0)
    return q0 + (q1 - q0) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)


def stream(arm: Arm, t0: float, t1: float, q_of: Callable[[float], np.ndarray], expires_in: float) -> List[Send]:
    """Setpoints every SP_DT from t0 to t1 (inclusive); ``q_of`` gets the time since t0."""
    n = int(np.floor((t1 - t0) / SP_DT + 1e-6))
    return [Send(round(t0 + k * SP_DT, 6), "joint_setpoint", setpoint_msg(arm, q_of(k * SP_DT), expires_in))
            for k in range(n + 1)]


def stream_fn(t0: float, t1: float, payload: Callable[["Ctx"], dict]) -> List[Send]:
    n = int(np.floor((t1 - t0) / SP_DT + 1e-6))
    return [Send(round(t0 + k * SP_DT, 6), "joint_setpoint", payload) for k in range(n + 1)]


def ramp_trajectory(arm: Arm, id: str, q0: np.ndarray, q1: np.ndarray, T: float, d: ContractDefaults) -> dict:
    times = [T * k / TRAJ_POINTS for k in range(TRAJ_POINTS + 1)]
    return trajectory_msg(arm, id, times, [min_jerk(q0, q1, T, t) for t in times], d)


def _toward_middle(arm: Arm, q: np.ndarray, step: float) -> np.ndarray:
    direction = np.where(q <= (arm.lower + arm.upper) / 2, 1.0, -1.0)
    return np.clip(q + direction * step, arm.lower + LIMIT_MARGIN, arm.upper - LIMIT_MARGIN)


def _motion(arm: Arm, q0: np.ndarray, mode: str, d: ContractDefaults, until: Optional[float] = None
            ) -> Tuple[List[Action], float, np.ndarray, float]:
    """A ramp toward ``offset_target``; returns (actions, mid, target, T). ``mid`` = START + T/2 (peak speed).

    Setpoint mode streams the ramp up to ``until`` (default: up to mid, exclusive); trajectory mode sends it as
    one trajectory at START.
    """
    target = offset_target(arm, q0)
    T = ramp_time(arm, q0, target)
    mid = round(START + T / 2, 6)
    if mode == "trajectory":
        return [Send(START, "joint_trajectory", ramp_trajectory(arm, MOTION_ID, q0, target, T, d))], mid, target, T
    end = mid - SP_DT if until is None else until
    return stream(arm, START, end, lambda t: min_jerk(q0, target, T, t), d.setpoint_expiry_s), mid, target, T


# ---------------------------------------------------------------- scenarios

def boot(arm, q0, mode, d) -> List[Action]:
    """Listens 3 s and sends nothing: the arm must stay still."""
    return [End(BOOT_LISTEN_S)]


def follow(arm, q0, mode, d) -> List[Action]:
    """Streams setpoints along a ramp (each joint 20 % of its range toward the middle, at most OFFSET_CAP_RAD), then watches 1.2 s."""
    target = offset_target(arm, q0)
    T = ramp_time(arm, q0, target)
    length = max(FOLLOW_STREAM_S, T + 0.3)
    acts = stream(arm, START, START + length - SP_DT, lambda t: min_jerk(q0, target, T, t), d.setpoint_expiry_s)
    return acts + [End(acts[-1].t + OBSERVE_AFTER_S)]


def traj(arm, q0, mode, d) -> List[Action]:
    """Sends a ramp (each joint 20 % of its range toward the middle, at most OFFSET_CAP_RAD) as one trajectory, waits for its end."""
    target = offset_target(arm, q0)
    T = ramp_time(arm, q0, target)
    return [Send(START, "joint_trajectory", ramp_trajectory(arm, TRAJ_ID, q0, target, T, d)),
            WaitStatus(status_pred("execution", ("succeeded", "failed", "cancelled", "stopped"), TRAJ_ID),
                       T + d.arrival_timeout_s + 0.5, "trajectory ends"),
            End(0.3)]


def expiry_step(arm: Arm, d: ContractDefaults) -> np.ndarray:
    """Per joint: v * (EXPIRY_STREAM_S + setpoint_expiry_s + EXPIRY_MARGIN_S) + EXPIRY_DISCRIMINATING_RAD
    + EXPIRY_EXTRA_RAD; OFFSET_FRACTION * range where the description has no velocity limit."""
    base = OFFSET_FRACTION * (arm.upper - arm.lower)
    v = np.asarray(arm.velocity, dtype=float)
    ok = np.isfinite(v) & (v > 0)
    fast = np.where(ok, v, 0.0) * (EXPIRY_STREAM_S + d.setpoint_expiry_s + EXPIRY_MARGIN_S) \
        + EXPIRY_DISCRIMINATING_RAD + EXPIRY_EXTRA_RAD
    return np.where(ok, fast, base)


def expiry(arm, q0, mode, d) -> List[Action]:
    """Streams a step target for 0.3 s, then stops sending: the arm must stop on the expiry.

    A4.expiry_stop needs the arm still more than 0.1 rad from the target at expires_in + 0.1 s after the last
    setpoint, so the step is not capped at 0.5 rad: each joint moves
    v * (0.3 s + setpoint_expiry_s + 0.1 s) + 0.1 rad + 0.05 rad toward the middle (v = the description's velocity limit; 20 %
    where it has none), clipped LIMIT_MARGIN inside the limits. The arm is velocity-limited, so it covers only
    what it can by then."""
    target = _toward_middle(arm, np.asarray(q0, dtype=float), expiry_step(arm, d))
    acts = stream(arm, START, START + EXPIRY_STREAM_S, lambda t: target, d.setpoint_expiry_s)
    return acts + [End(acts[-1].t + d.setpoint_expiry_s + d.stop_confirm_timeout_s + d.still_window_s + 0.1)]


def stop(arm, q0, mode, d) -> List[Action]:
    """Moves along the ramp and sends stop at its middle (peak speed): the arm must stop and hold."""
    acts, mid, _, _ = _motion(arm, q0, mode, d)
    return acts + [Send(mid, "stop", {"id": STOP_ID}),
                   WaitStatus(status_pred("stop", ("confirmed", "failed"), STOP_ID), d.stop_confirm_timeout_s + 0.2,
                              "stop answered"),
                   End(OBSERVE_AFTER_S)]


def _estop_at_speed(arm, q0, mode, d, estop_payload) -> Tuple[List[Action], np.ndarray]:
    """Motion, the estop at its peak speed, commands for PRE_CONFIRM_S more, then a wait for ``confirmed``.

    Returns the actions and the motion's target. Whatever follows is anchored at the end of the wait.
    """
    target = offset_target(arm, q0)
    T = ramp_time(arm, q0, target)
    mid = round(START + T / 2, 6)
    if mode == "setpoint":
        acts: List[Action] = stream(arm, START, mid + PRE_CONFIRM_S, lambda t: min_jerk(q0, target, T, t),
                                    d.setpoint_expiry_s)
        acts.append(Send(mid, "estop", estop_payload))
        acts.sort(key=lambda a: a.t)  # stable: the setpoint due at mid goes first, then the estop
    else:
        acts = [Send(START, "joint_trajectory", ramp_trajectory(arm, MOTION_ID, q0, target, T, d)),
                Send(mid, "estop", estop_payload),
                Send(mid + PRE_CONFIRM_S, "joint_trajectory", _latched_trajectory(arm, target, d))]
    acts.append(WaitStatus(status_pred("estop", ("confirmed",)), d.stop_confirm_timeout_s + 0.2 - PRE_CONFIRM_S,
                           "estop confirmed"))
    return acts, target


def _latched_trajectory(arm: Arm, target: np.ndarray, d: ContractDefaults) -> Callable[[Ctx], dict]:
    def latched(ctx: Ctx) -> dict:
        return trajectory_msg(arm, LATCHED_ID, [0.0, LATCH_S], [arm.clip(ctx.q), target], d)
    return latched


def estop(arm, q0, mode, d) -> List[Action]:
    """Moves along the ramp, estop at its middle, commands while latched, release, then a 0.1 rad move."""
    acts, far = _estop_at_speed(arm, q0, mode, d, {"reason": ESTOP_REASON})
    # after confirmed: LATCH_S of commands toward the motion's target, which a latched adapter must drop
    if mode == "setpoint":
        acts += stream(arm, 0.0, LATCH_S, lambda t: far, d.setpoint_expiry_s)
    else:
        latched = _latched_trajectory(arm, far, d)
        acts += [Send(0.0, "joint_trajectory", latched), Send(LATCH_S / 2, "joint_trajectory", latched),
                 Send(LATCH_S, "joint_trajectory", latched)]
    acts += [Send(LATCH_S + SP_DT, "release", {"id": RELEASE_ID}),
             WaitStatus(status_pred("release", ("done", "refused"), RELEASE_ID), 1.0, "release answered")]

    def target(ctx: Ctx) -> np.ndarray:
        return ctx.once("after_release", lambda: _toward_middle(arm, ctx.q, RELEASE_STEP))

    if mode == "setpoint":
        acts += stream_fn(0.3, 0.3 + RELEASE_CMD_S - SP_DT,
                          lambda ctx: setpoint_msg(arm, target(ctx), d.setpoint_expiry_s))
        return acts + [End(0.3 + RELEASE_CMD_S + OBSERVE_AFTER_S)]
    acts.append(Send(0.3, "joint_trajectory", lambda ctx: trajectory_msg(
        arm, AFTER_RELEASE_ID, [0.0, RELEASE_CMD_S], [arm.clip(ctx.q), target(ctx)], d)))
    return acts + [End(0.3 + RELEASE_CMD_S + OBSERVE_AFTER_S)]


def estop_bad(arm, q0, mode, d) -> List[Action]:
    """Moves along the ramp and sends a malformed estop at its middle: the arm must still stop."""
    acts, _ = _estop_at_speed(arm, q0, mode, d, MALFORMED_ESTOP)
    return acts + [End(0.2)]


def limit_joint(arm: Arm, q0: np.ndarray) -> Tuple[int, float, float]:
    """The joint that reaches a limit soonest at its velocity: (index, limit, distance)."""
    to_upper = (arm.upper - q0) / arm.velocity
    to_lower = (q0 - arm.lower) / arm.velocity
    j_up, j_lo = int(np.argmin(to_upper)), int(np.argmin(to_lower))
    if to_upper[j_up] <= to_lower[j_lo]:
        return j_up, float(arm.upper[j_up]), float(max(arm.upper[j_up] - q0[j_up], 0.0))
    return j_lo, float(arm.lower[j_lo]), float(max(q0[j_lo] - arm.lower[j_lo], 0.0))


def limits(arm, q0, mode, d) -> List[Action]:
    """Commands one joint 0.1 rad past a limit: the adapter must refuse it and the arm stay where it is."""
    j, limit, dist = limit_joint(arm, q0)
    bad = q0.copy()
    bad[j] = limit + (LIMIT_EXCESS if limit == arm.upper[j] else -LIMIT_EXCESS)
    v = float(arm.velocity[j])
    if mode == "trajectory":
        T = max(0.5, (dist + LIMIT_EXCESS) / (0.5 * v))
        return [Send(START, "joint_trajectory", trajectory_msg(arm, LIMITS_ID, [0.0, T], [q0, bad], d)),
                End(START + T + 0.6)]
    # long enough that an adapter ignoring the limit would get past it
    length = min(3.0, max(0.5, 1.5 * (dist + LIMIT_EXCESS) / v + 0.2))
    acts = stream(arm, START, START + length, lambda t: bad, d.setpoint_expiry_s)
    return acts + [End(acts[-1].t + 0.6)]


def upstream(arm, q0, mode, d) -> List[Action]:
    """Moves along the ramp; the probe exits at its middle: the arm must stop when its input is lost."""
    if mode == "setpoint":
        acts, mid, _, _ = _motion(arm, q0, mode, d)
        return acts + [End(mid)]
    # a trajectory that would still run well past upstream_lost_s after the probe exits at its middle
    target = offset_target(arm, q0)
    T = max(ramp_time(arm, q0, target), 2 * (d.upstream_lost_s + UPSTREAM_TRAJ_MARGIN_S))
    return [Send(START, "joint_trajectory", ramp_trajectory(arm, MOTION_ID, q0, target, T, d)), End(START + T / 2)]


# ---------------------------------------------------------------- end effector

def _ee_wait(id: str, d: ContractDefaults) -> WaitStatus:
    return WaitStatus(status_pred("end_effector", ("reached", "blocked", "failed"), id), d.ee_timeout_s + 0.2,
                      f"{id} ends")


def _ee_open_then_close(d: ContractDefaults) -> List[Action]:
    """Open (1.0) and wait for its end; the close (0.0) goes out at the new anchor (0.0)."""
    return [Send(START, "end_effector", ee_msg(EE_OPEN_ID, 1.0)), _ee_wait(EE_OPEN_ID, d),
            Send(0.0, "end_effector", ee_msg(EE_CLOSE_ID, 0.0))]


def ee_move(arm, q0, mode, d) -> List[Action]:
    """Opens the gripper, then closes it: each command must end reached (a close may end blocked on an object)."""
    return _ee_open_then_close(d) + [_ee_wait(EE_CLOSE_ID, d), End(0.5)]


def ee_estop(arm, q0, mode, d) -> List[Action]:
    """Opens the gripper, closes it and sends estop while it closes, then a command to open: it must hold."""
    return _ee_open_then_close(d) + [
        Send(EE_MID_S, "estop", {"reason": ESTOP_REASON}),
        WaitStatus(status_pred("estop", ("confirmed",)), d.stop_confirm_timeout_s + 0.2, "estop confirmed"),
        Send(0.2, "end_effector", ee_msg(EE_LATCHED_ID, 1.0)),
        End(EE_OBSERVE_S)]


def ee_bad(arm, q0, mode, d) -> List[Action]:
    """Sends five malformed gripper commands, 0.3 s apart: each must be refused and the gripper stay where it is."""
    bad: List[Payload] = [ee_msg(EE_RANGE_ID, 1.5), EE_NAN_COMMAND, {"position": 0.0, "effort": None},
                          EE_NOT_JSON, ee_msg(EE_EFFORT_ID, 0.0, 2.0)]
    acts: List[Action] = [Send(round(START + k * EE_BAD_DT, 6), "end_effector", b) for k, b in enumerate(bad)]
    return acts + [End(round(acts[-1].t + EE_OBSERVE_S, 6))]


def ee_stop(arm, q0, mode, d) -> List[Action]:
    """Opens the gripper, closes it and sends stop while it closes: the gripper must hold where it is."""
    return _ee_open_then_close(d) + [
        Send(EE_MID_S, "stop", {"id": EE_STOP_ID}),
        WaitStatus(status_pred("stop", ("confirmed", "failed"), EE_STOP_ID), d.stop_confirm_timeout_s + 0.2,
                   "stop answered"),
        End(EE_OBSERVE_S)]


@dataclass(frozen=True)
class Scenario:
    name: str
    build: Callable[..., List[Action]]
    keep_running_s: Callable[[ContractDefaults], float] = lambda d: 0.0  # adapter keeps running after End


SCENARIOS: Dict[str, Scenario] = {s.name: s for s in (
    Scenario("boot", boot),
    Scenario("follow", follow),
    Scenario("traj", traj),
    Scenario("expiry", expiry),
    Scenario("stop", stop),
    Scenario("estop", estop),
    Scenario("estop_bad", estop_bad),
    Scenario("limits", limits),
    Scenario("upstream", upstream, lambda d: d.upstream_lost_s + 0.5 + 0.5),
    Scenario("ee_move", ee_move),
    Scenario("ee_estop", ee_estop),
    Scenario("ee_bad", ee_bad),
    Scenario("ee_stop", ee_stop),
)}

MODE_SCENARIOS = {
    "setpoint": ("boot", "follow", "expiry", "stop", "estop", "estop_bad", "limits", "upstream"),
    "trajectory": ("boot", "traj", "stop", "estop", "estop_bad", "limits", "upstream"),
}
# both modes; run after the mode's scenarios when the adapter declares a gripper
EE_SCENARIOS = ("ee_move", "ee_estop", "ee_bad", "ee_stop")


def build(name: str, arm: Arm, q0: np.ndarray, mode: str, d: ContractDefaults) -> List[Action]:
    return SCENARIOS[name].build(arm, arm.clip(q0), mode, d)  # every command starts inside the limits


def script_duration(actions: Sequence[Action]) -> float:
    """Longest time from the script's start to its End (every wait taken to its timeout)."""
    total, segment = 0.0, 0.0
    for a in actions:
        if isinstance(a, WaitStatus):
            total += segment + a.timeout
            segment = 0.0
        else:
            segment = max(segment, a.t)
    return total + segment


def planned_duration(name: str, arm: Arm, mode: str, d: ContractDefaults) -> float:
    """Upper bound of the script's length for any start position: built from the middle of the ranges (the
    ramp's 20 % offset is never clipped there, and the nearest limit is farthest)."""
    return script_duration(build(name, arm, (arm.lower + arm.upper) / 2, mode, d)) + SCENARIOS[name].keep_running_s(d)


class Player:
    """Runs a script: ``start(now)``, then ``on_status(msg)`` for every arm_status and ``poll(now, ctx)`` often;
    ``poll`` returns the ``(port, payload)`` to send now. ``done`` once End is reached."""

    def __init__(self, actions: Sequence[Action]):
        self.actions = list(actions)
        self.i = 0
        self.anchor = 0.0
        self.wait_since = 0.0
        self.hit = False
        self.last_status: Optional[dict] = None
        self.done = False

    def _current(self) -> Optional[Action]:
        return self.actions[self.i] if self.i < len(self.actions) else None

    def _enter(self, now: float) -> None:
        a = self._current()
        if isinstance(a, WaitStatus):
            self.wait_since = now
            self.hit = self.last_status is not None and bool(a.pred(self.last_status))

    def start(self, now: float) -> None:
        self.anchor = now
        self._enter(now)

    def on_status(self, msg: dict) -> None:
        self.last_status = msg
        a = self._current()
        if isinstance(a, WaitStatus) and a.pred(msg):
            self.hit = True

    def poll(self, now: float, ctx: Ctx) -> List[Tuple[str, Union[dict, bytes]]]:
        out = []
        while not self.done:
            a = self._current()
            if a is None:
                self.done = True
            elif isinstance(a, Send):
                if now - self.anchor + 1e-9 < a.t:
                    break
                payload = a.payload(ctx) if callable(a.payload) else a.payload
                out.append((a.port, payload))
                self.i += 1
                self._enter(now)
            elif isinstance(a, WaitStatus):
                if not self.hit and now - self.wait_since < a.timeout:
                    break
                self.anchor = now
                self.i += 1
                self._enter(now)
            else:  # End
                if now - self.anchor + 1e-9 < a.t:
                    break
                self.done = True
        return out
