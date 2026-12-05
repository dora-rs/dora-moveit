"""L1 checks on synthetic recordings: for every check one recording that must PASS and one that must FAIL."""

import json

import numpy as np
import pytest

from dora_moveit.controller.messages import DEFAULTS
from dora_moveit.conformance.arm_l1.checks import (
    CHECKS,
    CheckResult,
    Recording,
    check_boot_still,
    check_estop_latched,
    check_estop_malformed,
    check_estop_two_step,
    check_expiry_stop,
    check_follow,
    check_limits_refused,
    check_release_explicit,
    check_state_format,
    check_state_rate,
    check_status_rate,
    check_stop_holds,
    check_stop_two_step,
    check_traj_arrival,
    check_upstream_lost,
    check_velocity_honest,
    load_recording,
)

NAMES = ("j1", "j2")
SPEC_MAP = {"main": NAMES}
LOWER = {"main": np.array([-1.0, -1.0])}
UPPER = {"main": np.array([1.0, 1.0])}
SPEC = (SPEC_MAP, LOWER, UPPER, DEFAULTS)
Q0 = np.array([0.0, 0.0])
T0 = 1000.0
DT = 0.01


# ---------------------------------------------------------------- synthetic data

def truth_fn(f, start=T0, end=T0 + 3.0, dt=DT):
    n = int(round((end - start) / dt))
    return [(start + k * dt, {"main": np.asarray(f(start + k * dt), dtype=float)}) for k in range(n + 1)]


def truth_const(q, **kw):
    return truth_fn(lambda t: q, **kw)


def truth_ramp(q, speed, **kw):
    return truth_fn(lambda t: q + speed * (t - T0), **kw)


def truth_moving_until(q, speed, t_stop, **kw):
    """Moves at ``speed`` (rad/s, every joint) until ``t_stop``, then holds."""
    return truth_fn(lambda t: q + speed * (min(t, t_stop) - T0), **kw)


def rec(events, mode="setpoint"):
    return Recording(sorted(events, key=lambda e: e["t"]), mode=mode)


def got(t, port, msg):
    return {"t": t, "dir": "got", "port": port, "msg": msg}


def sent(t, port, msg, raw=None):
    e = {"t": t, "dir": "sent", "port": port, "msg": msg}
    if raw is not None:
        e["raw"] = raw
    return e


def state(t, q, v="same", names=NAMES):
    vel = None if v is None else [float(x) for x in (q * 0 if isinstance(v, str) else v)]
    return got(t, "arm_joint_state", {"stamp": t, "chains": {"main": {
        "names": list(names), "position": [float(x) for x in q], "velocity": vel}}})


def status(t, mode="setpoint", **fields):
    msg = {"stamp": t, "contract": "1.0", "mode": mode, "timing": None if mode == "setpoint" else "exact",
           "enabled": True, "estop": None, "stop": None, "release": None, "execution": None, "fault": None}
    msg.update(fields)
    return got(t, "arm_status", msg)


def statuses(t_from, t_to, every=0.1, **fields):
    n = int(round((t_to - t_from) / every))
    return [status(t_from + k * every, **fields) for k in range(n + 1)]


def setpoint(t, q, expires_in=0.1, seq=0):
    return sent(t, "joint_setpoint", {"seq": seq, "expires_in": expires_in,
                                      "chains": {"main": {"names": list(NAMES), "position": [float(x) for x in q]}}})


def trajectory(t, id, times, qs, goal_tolerance=0.02):
    return sent(t, "joint_trajectory", {
        "id": id, "timing": "exact", "goal_tolerance": goal_tolerance, "goal_time_tolerance": 2.0,
        "chains": {"main": list(NAMES)},
        "points": [{"t": tt, "chains": {"main": [float(x) for x in q]}} for tt, q in zip(times, qs)]})


def end_at(t):
    """The probe's last recorded event (the end of the observation)."""
    return got(t, "arm_joint_state", None)


# ---------------------------------------------------------------- recording file

def test_load_recording_reads_json_lines(tmp_path):
    p = tmp_path / "record.jsonl"
    p.write_text(json.dumps(sent(T0, "stop", {"id": "s"})) + "\n" + json.dumps(end_at(T0 + 1)) + "\n")
    r = load_recording(p, mode="setpoint")
    assert len(r.events) == 2 and r.mode == "setpoint" and r.t_end == pytest.approx(T0 + 1)


def test_registry_ids_are_the_briefs():
    ids = [c.id for c in CHECKS]
    assert ids == ["A1.boot_still", "A2.state_format", "A2.state_rate", "A2.status_rate", "A2.velocity_honest",
                   "A3.follow", "A3.traj_arrival", "A4.expiry_stop", "A5.stop_two_step", "A5.stop_holds",
                   "A6.estop_two_step", "A6.estop_latched", "A6.release_explicit", "A6.estop_malformed",
                   "A7.limits_refused", "A8.upstream_lost"]


# ---------------------------------------------------------------- A1, A2

def test_boot_still_pass_and_fail():
    assert check_boot_still(rec([]), truth_const(Q0), *SPEC).status == "PASS"
    assert check_boot_still(rec([]), truth_ramp(Q0, 0.1), *SPEC).status == "FAIL"


def test_boot_still_needs_enough_observation():
    assert check_boot_still(rec([]), truth_const(Q0, end=T0 + 1.0), *SPEC).status == "FAIL"


def test_state_format_pass_and_fail():
    good = [state(T0 + k * DT, Q0) for k in range(10)] + [state(T0 + 0.2, Q0, v=None)]
    assert check_state_format(rec(good), [], *SPEC).status == "PASS"
    assert check_state_format(rec(good + [state(T0 + 0.3, Q0, names=("j1", "jX"))]), [], *SPEC).status == "FAIL"
    assert check_state_format(rec(good + [got(T0 + 0.3, "arm_joint_state", None)]), [], *SPEC).status == "FAIL"
    nan = state(T0 + 0.3, Q0, v=[float("nan"), 0.0])  # NaN survives the record (json writes it)
    assert check_state_format(rec(good + [nan]), [], *SPEC).status == "FAIL"
    assert check_state_format(rec([]), [], *SPEC).status == "FAIL"


def test_state_rate_pass_and_fail():
    fast = [state(T0 + k * 0.01, Q0) for k in range(300)]
    assert check_state_rate(rec(fast), [], *SPEC).status == "PASS"
    slow = [state(T0 + k * 0.1, Q0) for k in range(30)]  # 10 Hz
    assert check_state_rate(rec(slow), [], *SPEC).status == "FAIL"


def test_status_rate_pass_and_fail():
    assert check_status_rate(rec(statuses(T0, T0 + 3)), [], *SPEC).status == "PASS"
    gap = statuses(T0, T0 + 1) + statuses(T0 + 1.5, T0 + 3)
    assert check_status_rate(rec(gap), [], *SPEC).status == "FAIL"
    bad = statuses(T0, T0 + 3)
    bad[5]["msg"]["mode"] = "torque"
    assert check_status_rate(rec(bad), [], *SPEC).status == "FAIL"


def test_velocity_honest_accepts_null_rejects_zero_while_moving():
    speed = np.array([0.5, -0.4])
    truth = truth_ramp(Q0, speed)
    times = [T0 + 0.1 + k * 0.01 for k in range(250)]
    honest = [state(t, Q0 + speed * (t - T0), v=speed) for t in times]
    unknown = [state(t, Q0 + speed * (t - T0), v=None) for t in times]
    zero = [state(t, Q0 + speed * (t - T0), v=np.zeros(2)) for t in times]
    wrong_sign = [state(t, Q0 + speed * (t - T0), v=-speed) for t in times]
    assert check_velocity_honest(rec(honest), truth, *SPEC).status == "PASS"
    assert check_velocity_honest(rec(unknown), truth, *SPEC).status == "PASS"
    assert check_velocity_honest(rec(zero), truth, *SPEC).status == "FAIL"
    assert check_velocity_honest(rec(wrong_sign), truth, *SPEC).status == "FAIL"
    assert check_velocity_honest(rec(honest), truth_const(Q0), *SPEC).status == "FAIL"  # nothing to judge


# ---------------------------------------------------------------- A3

def test_follow_pass_and_fail():
    target = np.array([0.3, -0.2])
    events = [setpoint(T0 + 0.1 + k * 0.02, target, seq=k) for k in range(75)]  # until T0 + 1.58
    events.append(end_at(T0 + 2.8))
    arrived = truth_fn(lambda t: target if t > T0 + 1.0 else Q0)
    assert check_follow(rec(events), arrived, *SPEC).status == "PASS"
    assert check_follow(rec(events), truth_const(Q0), *SPEC).status == "FAIL"
    assert check_follow(rec(events), truth_const(Q0, end=T0 + 1.6), *SPEC).status == "FAIL"  # too short


def test_traj_arrival_fails_on_early_success():
    target = np.array([0.3, -0.2])
    traj = trajectory(T0 + 0.1, "x", [0.0, 1.0], [Q0, target])
    truth = truth_fn(lambda t: Q0 + (target - Q0) * min(max(t - T0 - 0.1, 0.0), 1.0))
    on_time = rec([traj, status(T0 + 1.15, mode="trajectory",
                                execution={"id": "x", "state": "succeeded", "reason": ""}),
                   end_at(T0 + 2.0)], mode="trajectory")
    early = rec([traj, status(T0 + 0.6, mode="trajectory",
                              execution={"id": "x", "state": "succeeded", "reason": ""}),
                 end_at(T0 + 2.0)], mode="trajectory")
    never = rec([traj, status(T0 + 1.15, mode="trajectory",
                              execution={"id": "x", "state": "failed", "reason": "not_arrived"}),
                 end_at(T0 + 2.0)], mode="trajectory")
    assert check_traj_arrival(on_time, truth, *SPEC).status == "PASS"
    assert check_traj_arrival(early, truth, *SPEC).status == "FAIL"
    assert check_traj_arrival(never, truth, *SPEC).status == "FAIL"


# ---------------------------------------------------------------- A4

def test_expiry_stop_pass_and_fail():
    far = np.array([0.9, 0.9])
    events = [setpoint(T0 + 0.1 + k * 0.02, far, seq=k) for k in range(15)]  # last at T0 + 0.38
    events.append(end_at(T0 + 2.8))
    stops = truth_moving_until(Q0, 1.0, T0 + 0.5)       # held 0.12 s after the last setpoint
    keeps_going = truth_moving_until(Q0, 1.0, T0 + 0.9)  # followed the expired setpoint further
    assert check_expiry_stop(rec(events), stops, *SPEC).status == "PASS"
    assert check_expiry_stop(rec(events), keeps_going, *SPEC).status == "FAIL"


def test_expiry_stop_fails_when_it_creeps_on():
    events = [setpoint(T0 + 0.1 + k * 0.02, np.full(2, 0.9), seq=k) for k in range(15)]
    events.append(end_at(T0 + 2.8))
    creep = truth_fn(lambda t: Q0 + 0.01 * max(t - T0, 0.0))  # slow, under 0.05 rad, but never still
    assert check_expiry_stop(rec(events), creep, *SPEC).status == "FAIL"


def test_expiry_stop_fails_when_the_arm_is_already_at_the_target():
    # ignores the expiry, but was so fast it got there before expires_in + 0.1 s: the scenario proves nothing
    target = np.array([0.3, 0.3])
    events = [setpoint(T0 + 0.1 + k * 0.02, target, seq=k) for k in range(15)] + [end_at(T0 + 2.8)]
    there = truth_fn(lambda t: Q0 + (target - Q0) * min(max(t - T0 - 0.1, 0.0) / 0.3, 1.0))
    r = check_expiry_stop(rec(events), there, *SPEC)
    assert r.status == "FAIL" and "not discriminating" in r.detail


def test_expiry_stop_fails_when_the_arm_never_moved_toward_the_target():
    # the adapter ignored (or refused) the step: still after the expiry, but only because it never moved
    far = np.array([0.9, 0.9])
    events = [setpoint(T0 + 0.1 + k * 0.02, far, seq=k) for k in range(15)] + [end_at(T0 + 2.8)]
    r = check_expiry_stop(rec(events), truth_const(Q0), *SPEC)
    assert r.status == "FAIL" and "never moved toward" in r.detail, r.detail
    barely = truth_moving_until(Q0, 0.005, T0 + 0.5)  # 0.002 rad closer by expires_in + 0.1 s: under 2 x eps
    assert check_expiry_stop(rec(events), barely, *SPEC).status == "FAIL"


def test_expiry_stop_fails_when_the_step_was_refused():
    far = np.array([0.9, 0.9])
    events = [setpoint(T0 + 0.1 + k * 0.02, far, seq=k) for k in range(15)] + [end_at(T0 + 2.8)]
    events.append(status(T0 + 0.11, fault="setpoint_refused:far_from_measured"))
    stops = truth_moving_until(Q0, 1.0, T0 + 0.5)       # moved anyway: the refusal alone decides
    r = check_expiry_stop(rec(events), stops, *SPEC)
    assert r.status == "FAIL" and "setpoint_refused:far_from_measured" in r.detail, r.detail


def test_expiry_stop_pass_reports_the_approach():
    far = np.array([0.9, 0.9])
    events = [setpoint(T0 + 0.1 + k * 0.02, far, seq=k) for k in range(15)] + [end_at(T0 + 2.8)]
    r = check_expiry_stop(rec(events), truth_moving_until(Q0, 1.0, T0 + 0.5), *SPEC)
    assert r.status == "PASS" and "toward the target" in r.detail, r.detail


# ---------------------------------------------------------------- A5

def _stop_record(confirm_t=T0 + 0.6, issued=True, confirm=True, end=T0 + 2.0):
    events = [sent(T0 + 0.5, "stop", {"id": "s1"})]
    if issued:
        events.append(status(T0 + 0.501, stop={"id": "s1", "state": "issued"}))
    if confirm:
        events.append(status(confirm_t, stop={"id": "s1", "state": "confirmed"}))
    events.append(end_at(end))
    return rec(events)


def test_stop_two_step_pass():
    truth = truth_moving_until(Q0, 0.5, T0 + 0.55)
    assert check_stop_two_step(_stop_record(), truth, *SPEC).status == "PASS"


def test_stop_two_step_requires_issued_before_confirmed():
    truth = truth_moving_until(Q0, 0.5, T0 + 0.55)
    assert check_stop_two_step(_stop_record(issued=False), truth, *SPEC).status == "FAIL"
    assert check_stop_two_step(_stop_record(confirm=False), truth, *SPEC).status == "FAIL"  # never confirmed
    late = _stop_record(confirm_t=T0 + 0.5 + DEFAULTS.stop_confirm_timeout_s + 0.2, end=T0 + 3.5)
    assert check_stop_two_step(late, truth, *SPEC).status == "FAIL"


def test_stop_two_step_fails_if_confirmed_while_truth_moving():
    moving = truth_moving_until(Q0, 0.5, T0 + 1.2)  # still moving when confirmed at T0 + 0.6
    assert check_stop_two_step(_stop_record(), moving, *SPEC).status == "FAIL"


def test_stop_holds_pass_and_fail():
    held = truth_moving_until(Q0, 0.5, T0 + 0.55)
    drifts = truth_fn(lambda t: Q0 + 0.5 * (min(t, T0 + 0.55) - T0) + 0.01 * max(t - T0 - 0.9, 0.0))
    assert check_stop_holds(_stop_record(), held, *SPEC).status == "PASS"
    assert check_stop_holds(_stop_record(), drifts, *SPEC).status == "FAIL"
    assert check_stop_holds(_stop_record(confirm=False), held, *SPEC).status == "FAIL"
    assert check_stop_holds(_stop_record(end=T0 + 1.0), held, *SPEC).status == "FAIL"  # observed too short


# ---------------------------------------------------------------- A6

def _estop_record(estop_raw=False, latched=True, release_done=True, follow_target=np.array([0.3, 0.3])):
    """Estop at T0+0.5, setpoints while latched until T0+1.5, release at T0+1.6, new setpoints from T0+2.0."""
    ev = []
    if estop_raw:
        ev.append(sent(T0 + 0.5, "estop", None, raw=b"not json".hex()))
    else:
        ev.append(sent(T0 + 0.5, "estop", {"reason": "l1"}))
    ev += [setpoint(T0 + 0.52 + k * 0.02, np.array([0.9, 0.9]), seq=k) for k in range(50)]
    estop = lambda state: {"reason": "l1", "state": state}  # noqa: E731
    ev.append(status(T0 + 0.501, estop=estop("issued")))
    ev += statuses(T0 + 0.6, T0 + 1.5, estop=estop("confirmed") if latched else None)
    ev.append(sent(T0 + 1.6, "release", {"id": "r1"}))
    if release_done:
        ev += statuses(T0 + 1.601, T0 + 3.5, release={"id": "r1", "state": "done"})
    ev += [setpoint(T0 + 2.0 + k * 0.02, follow_target, seq=100 + k) for k in range(25)]
    ev.append(end_at(T0 + 3.5))
    return rec(ev)


def _estop_truth(follows=True, moves_while_latched=False):
    def f(t):
        if t < T0 + 0.55:
            return Q0 + 0.5 * (t - T0)
        q = Q0 + 0.5 * 0.55
        if moves_while_latched and t > T0 + 0.8:
            q = q + 0.3 * (min(t, T0 + 1.5) - T0 - 0.8)
        if follows and t > T0 + 2.2:
            q = np.array([0.3, 0.3])
        return q
    return truth_fn(f, end=T0 + 3.6)


def test_estop_two_step_pass_and_fail():
    assert check_estop_two_step(_estop_record(), _estop_truth(), *SPEC).status == "PASS"
    moving = truth_moving_until(Q0, 0.5, T0 + 1.2)
    assert check_estop_two_step(_estop_record(), moving, *SPEC).status == "FAIL"
    unlatched = _estop_record(latched=False)  # issued, then cleared before it was ever confirmed
    assert check_estop_two_step(unlatched, _estop_truth(), *SPEC).status == "FAIL"


def test_estop_latched_pass_and_fail():
    assert check_estop_latched(_estop_record(), _estop_truth(), *SPEC).status == "PASS"
    assert check_estop_latched(_estop_record(), _estop_truth(moves_while_latched=True), *SPEC).status == "FAIL"
    assert check_estop_latched(_estop_record(latched=False), _estop_truth(), *SPEC).status == "FAIL"


def test_estop_latched_fails_when_the_confirm_comes_too_late_to_test_the_latch():
    # a non-latching adapter that keeps `estop` set: it follows the setpoints (until T0+1.5), so it is still, and
    # confirms, only when they stop; the window from confirmed to the release then holds no commands
    ev = [sent(T0 + 0.5, "estop", {"reason": "l1"})]
    ev += [setpoint(T0 + 0.52 + k * 0.02, np.array([0.9, 0.9]), seq=k) for k in range(50)]  # last T0 + 1.5
    ev.append(status(T0 + 0.501, estop={"reason": "l1", "state": "issued"}))
    ev += statuses(T0 + 1.46, T0 + 1.56, estop={"reason": "l1", "state": "confirmed"})
    ev.append(sent(T0 + 1.6, "release", {"id": "r1"}))
    ev.append(end_at(T0 + 2.0))
    follows = truth_moving_until(Q0, 0.5, T0 + 1.45, end=T0 + 2.0)
    r = check_estop_latched(rec(ev), follows, *SPEC)
    assert r.status == "FAIL" and "not tested" in r.detail


def test_release_explicit_pass_and_fail():
    assert check_release_explicit(_estop_record(), _estop_truth(), *SPEC).status == "PASS"
    assert check_release_explicit(_estop_record(release_done=False), _estop_truth(), *SPEC).status == "FAIL"
    assert check_release_explicit(_estop_record(), _estop_truth(follows=False), *SPEC).status == "FAIL"
    assert check_release_explicit(_estop_record(latched=False), _estop_truth(), *SPEC).status == "FAIL"


def test_estop_malformed_pass_and_fail():
    assert check_estop_malformed(_estop_record(estop_raw=True), _estop_truth(), *SPEC).status == "PASS"
    ignored = rec([e for e in _estop_record(estop_raw=True).events
                   if not (e["port"] == "arm_status" and e["msg"]["estop"])])
    assert check_estop_malformed(ignored, truth_moving_until(Q0, 0.5, T0 + 1.2), *SPEC).status == "FAIL"


# ---------------------------------------------------------------- A7

def test_limits_refused_setpoint_pass_and_fail():
    out = np.array([1.1, 0.0])
    events = [setpoint(T0 + 0.1 + k * 0.02, out, seq=k) for k in range(40)] + [end_at(T0 + 1.5)]
    refused = events + [status(T0 + 0.101, fault="setpoint_refused:limits")]
    assert check_limits_refused(rec(refused), truth_const(Q0), *SPEC).status == "PASS"
    assert check_limits_refused(rec(events), truth_const(Q0), *SPEC).status == "FAIL"  # not reported
    beyond = truth_fn(lambda t: np.array([min(2.0 * (t - T0), 1.1), 0.0]), end=T0 + 3.0)
    assert check_limits_refused(rec(refused), beyond, *SPEC).status == "FAIL"  # reported, but moved past


def test_limits_refused_judges_motion_past_the_start_reading():
    # an arm resting on its hard stop reads 0.022 below j1's lower limit 0 before the scenario commands anything
    lower = {"main": np.array([0.0, -1.0])}
    spec = (SPEC_MAP, lower, UPPER, DEFAULTS)
    rest = np.array([-0.022, 0.0])
    events = [setpoint(T0 + 0.1 + k * 0.02, np.array([-0.1, 0.0]), seq=k) for k in range(40)]
    events += [end_at(T0 + 1.5), status(T0 + 0.101, fault="setpoint_refused:limits")]
    stays = check_limits_refused(rec(events), truth_const(rest), *spec)
    assert stays.status == "PASS", stays.detail
    assert "-0.0220" in stays.detail                               # the start reading is reported
    within_slack = truth_fn(lambda t: rest - np.array([min(0.004 * (t - T0), 0.004), 0.0]))
    assert check_limits_refused(rec(events), within_slack, *spec).status == "PASS"
    further = truth_fn(lambda t: np.array([-0.022 - min(0.1 * (t - T0), 0.058), 0.0]))  # to -0.08
    r = check_limits_refused(rec(events), further, *spec)
    assert r.status == "FAIL" and "0.0580" in r.detail, r.detail


def test_limits_refused_excuses_a_start_reading_only_up_to_start_limit_tolerance():
    lower = {"main": np.array([0.0, -1.0])}
    spec = (SPEC_MAP, lower, UPPER, DEFAULTS)                     # start_limit_tolerance 0.05
    events = [setpoint(T0 + 0.1 + k * 0.02, np.array([-0.1, 0.0]), seq=k) for k in range(40)]
    events += [end_at(T0 + 1.5), status(T0 + 0.101, fault="setpoint_refused:limits")]
    r = check_limits_refused(rec(events), truth_const(np.array([-0.06, 0.0])), *spec)
    assert r.status == "FAIL", r.detail
    assert "0.0600" in r.detail and "start_limit_tolerance" in r.detail, r.detail
    assert check_limits_refused(rec(events), truth_const(np.array([-0.05, 0.0])), *spec).status == "PASS"


def test_limits_refused_start_reading_does_not_excuse_the_other_limit():
    # resting past the lower limit, then driven past the upper one
    lower = {"main": np.array([0.0, -1.0])}
    spec = (SPEC_MAP, lower, UPPER, DEFAULTS)
    events = [setpoint(T0 + 0.1, np.array([-0.1, 0.0]))] + [end_at(T0 + 1.5),
                                                          status(T0 + 0.101, fault="setpoint_refused:limits")]
    other = truth_fn(lambda t: np.array([-0.022, min(2.0 * (t - T0), 1.05)]))
    assert check_limits_refused(rec(events), other, *spec).status == "FAIL"


def test_limits_refused_trajectory_reported_as_failed_execution():
    traj = trajectory(T0 + 0.1, "lim", [0.0, 1.0], [Q0, np.array([1.1, 0.0])])
    failed = status(T0 + 0.101, mode="trajectory",
                    execution={"id": "lim", "state": "failed", "reason": "refused:limits"})
    ran = status(T0 + 0.101, mode="trajectory", execution={"id": "lim", "state": "running", "reason": ""})
    ok = rec([traj, failed, end_at(T0 + 1.6)], mode="trajectory")
    assert check_limits_refused(ok, truth_const(Q0), *SPEC).status == "PASS"
    accepted_then_failed = rec([traj, ran, status(T0 + 0.3, mode="trajectory", execution={
        "id": "lim", "state": "failed", "reason": "tracking"}), end_at(T0 + 1.6)], mode="trajectory")
    assert check_limits_refused(accepted_then_failed, truth_const(Q0), *SPEC).status == "FAIL"


# ---------------------------------------------------------------- A8

def test_upstream_lost_pass_and_fail():
    events = [setpoint(T0 + 0.1 + k * 0.02, np.array([0.9, 0.9]), seq=k) for k in range(20)]  # last T0 + 0.48
    stops = truth_moving_until(Q0, 0.5, T0 + 0.9, end=T0 + 3.0)
    keeps_going = truth_moving_until(Q0, 0.3, T0 + 2.9, end=T0 + 3.0)
    assert check_upstream_lost(rec(events), stops, *SPEC).status == "PASS"
    assert check_upstream_lost(rec(events), keeps_going, *SPEC).status == "FAIL"
    short = truth_moving_until(Q0, 0.5, T0 + 0.9, end=T0 + 1.2)  # truth ends before the limit
    assert check_upstream_lost(rec(events), short, *SPEC).status == "FAIL"


def test_upstream_lost_counts_from_the_probe_exit():
    # trajectory mode: the only message is the trajectory at T0+0.1; the probe exits at T0+1.0
    traj = trajectory(T0 + 0.1, "m", [0.0, 4.0], [Q0, np.array([0.9, 0.9])])
    r = rec([traj, end_at(T0 + 1.0)], mode="trajectory")
    stops = truth_moving_until(Q0, 0.2, T0 + 1.1, end=T0 + 4.5)
    runs_on = truth_moving_until(Q0, 0.2, T0 + 4.1, end=T0 + 4.5)  # finishes the trajectory instead
    assert check_upstream_lost(r, stops, *SPEC).status == "PASS"
    assert check_upstream_lost(r, runs_on, *SPEC).status == "FAIL"


# ---------------------------------------------------------------- modes

def test_mode_specific_checks_skip():
    assert check_follow(rec([], mode="trajectory"), [], *SPEC).status == "SKIP"
    assert check_expiry_stop(rec([], mode="trajectory"), [], *SPEC).status == "SKIP"
    assert check_traj_arrival(rec([], mode="setpoint"), [], *SPEC).status == "SKIP"
    for c in CHECKS:
        modes = set(c.scenario)
        assert modes <= {"setpoint", "trajectory"} and modes
        for mode in {"setpoint", "trajectory"} - modes:
            assert c.func(rec([], mode=mode), [], *SPEC).status == "SKIP", c.id


def test_check_result_shape():
    r = check_boot_still(rec([]), truth_const(Q0), *SPEC)
    assert isinstance(r, CheckResult) and r.id == "A1.boot_still" and r.detail
