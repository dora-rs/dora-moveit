"""L1 checks on synthetic recordings: for every check one recording that must PASS and one that must FAIL."""

import json
import math

import numpy as np
import pytest

from dora_moveit.controller.messages import DEFAULTS
from dora_moveit.conformance.arm_l1.checks import (
    CHECKS,
    CheckResult,
    Recording,
    check_boot_still,
    check_ee_estop_holds,
    check_ee_malformed_refused,
    check_ee_open_close,
    check_ee_stop_holds,
    check_estop_latched,
    check_estop_malformed,
    check_estop_two_step,
    check_expiry_stop,
    check_follow,
    check_limits_refused,
    check_release_explicit,
    check_state_format,
    check_source_stamps,
    check_state_rate,
    check_status_rate,
    check_stop_holds,
    check_stop_two_step,
    check_traj_arrival,
    check_upstream_lost,
    check_velocity_honest,
    load_recording,
)
from dora_moveit.conformance.arm_l1.run import judge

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
                   "A7.limits_refused", "A8.upstream_lost", "A9.source_stamps",
                   "E1.open_close", "E2.estop_holds", "E3.malformed_refused", "E4.stop_holds"]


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


# ---------------------------------------------------------------- E (end effector)

E_IDS = ["E1.open_close", "E2.estop_holds", "E3.malformed_refused", "E4.stop_holds"]
E_FUNCS = (check_ee_open_close, check_ee_estop_holds, check_ee_malformed_refused, check_ee_stop_holds)
TAU = 0.2  # the synthetic gripper is first order, like the reference stand-in's


def ee_truth(f, start=T0, end=T0 + 3.0, dt=DT):
    n = int(round((end - start) / dt))
    return [(start + k * dt, float(f(start + k * dt))) for k in range(n + 1)]


def ee_status(t, id=None, state="idle", position=0.5, target=None, fault=None):
    return status(t, end_effector={"kind": "gripper", "position": position, "target": target, "id": id,
                                   "state": state, "fault": fault})


def ee_cmd(t, id, position, effort=None):
    return sent(t, "end_effector", {"id": id, "position": position, "effort": effort})


def gripper(t_open=T0 + 0.1, t_close=T0 + 0.9, t_hold=None, after_hold=None):
    """0.5 until ``t_open``, toward 1.0, from ``t_close`` toward 0.0; frozen from ``t_hold`` (or ``after_hold(t,
    held)``)."""
    def f(t):
        def free(t):
            if t < t_open:
                return 0.5
            if t < t_close:
                return 1.0 - 0.5 * math.exp(-(t - t_open) / TAU)
            return free(t_close - 1e-12) * math.exp(-(t - t_close) / TAU)
        if t_hold is None or t < t_hold:
            return free(t)
        held = free(t_hold)
        return held if after_hold is None else after_hold(t, held)
    return f


def _move_record(open_answer=(T0 + 0.8, "reached"), close_answer=(T0 + 1.8, "reached")):
    ev = [ee_cmd(T0 + 0.1, "l1_ee_open", 1.0), ee_status(T0 + 0.11, "l1_ee_open", "moving", target=1.0)]
    ev.append(ee_status(open_answer[0], "l1_ee_open", open_answer[1], target=1.0))
    ev += [ee_cmd(T0 + 0.9, "l1_ee_close", 0.0), ee_status(T0 + 0.91, "l1_ee_close", "moving", target=0.0)]
    ev.append(ee_status(close_answer[0], "l1_ee_close", close_answer[1], target=0.0))
    ev.append(end_at(max(close_answer[0], open_answer[0]) + 0.5))
    return rec(ev)


def test_e1_pass_and_late_answer_fails():
    truth = ee_truth(gripper(), end=T0 + 8.0)
    r = check_ee_open_close(_move_record(), truth, *SPEC)
    assert r.status == "PASS", r.detail
    late = _move_record(open_answer=(T0 + 0.1 + DEFAULTS.ee_timeout_s + 0.3, "reached"),
                        close_answer=(T0 + 0.1 + DEFAULTS.ee_timeout_s + 1.0, "reached"))
    r = check_ee_open_close(late, truth, *SPEC)
    assert r.status == "FAIL" and "l1_ee_open" in r.detail and "limit" in r.detail, r.detail
    never = rec([e for e in _move_record().events if (e["msg"] or {}).get("end_effector", {}).get("state")
                 not in ("reached",)])
    assert check_ee_open_close(never, truth, *SPEC).status == "FAIL"


def test_e1_blocked_close_passes_blocked_open_fails():
    on_object = ee_truth(gripper(t_hold=T0 + 1.1))   # the close stops on an object at about 0.37
    assert check_ee_open_close(_move_record(close_answer=(T0 + 1.5, "blocked")), on_object, *SPEC).status == "PASS"
    r = check_ee_open_close(_move_record(open_answer=(T0 + 0.8, "blocked")), ee_truth(gripper()), *SPEC)
    assert r.status == "FAIL" and "blocked" in r.detail, r.detail
    failed = _move_record(close_answer=(T0 + 1.0, "failed"))
    assert check_ee_open_close(failed, ee_truth(gripper()), *SPEC).status == "FAIL"


def test_e1_reached_far_from_target_fails():
    early = _move_record(open_answer=(T0 + 0.3, "reached"))   # truth 0.82 then
    r = check_ee_open_close(early, ee_truth(gripper()), *SPEC)
    assert r.status == "FAIL" and "l1_ee_open" in r.detail and "0.03" in r.detail, r.detail


def _ee_field(id, state, position=0.45, target=None, fault=None):
    return {"kind": "gripper", "position": position, "target": target, "id": id, "state": state, "fault": fault}


def _hold_record(port, request, answer_field, end=T0 + 2.3, close_end=None, latched=("failed", None, "estop_latched")):
    """Open, close at T0+0.9 (moving at T0+0.91), the stop or estop at T0+1.05 (issued at T0+1.06, confirmed from
    T0+1.3). From the issued status on, every status reports the close as ``close_end`` ``(state, fault)`` (default:
    failed with ``stopped`` / ``estop``, as the contract says). Estop: a command at T0+1.5, answered at T0+1.51 with
    ``latched`` ``(state, target, reason)`` (None: not answered)."""
    state, fault = close_end or ("failed", "estop" if port == "estop" else "stopped")
    ee = _ee_field("l1_ee_close", state, target=None if state == "failed" else 0.0, fault=fault)
    ev = _move_record(close_answer=(T0 + 5.0, "reached")).events
    ev = [e for e in ev if e["t"] < T0 + 1.0]
    ev.append(sent(T0 + 1.05, port, request))
    ev.append(status(T0 + 1.06, end_effector=ee, **{answer_field: dict(request, state="issued")}))
    ev += statuses(T0 + 1.3, end - 0.01, end_effector=ee, **{answer_field: dict(request, state="confirmed")})
    if port == "estop":
        ev.append(ee_cmd(T0 + 1.5, "l1_ee_latched", 1.0))
        if latched is not None:
            l_state, l_target, reason = latched
            ev.append(status(T0 + 1.51, estop=dict(request, state="confirmed"), end_effector=_ee_field(
                "l1_ee_latched", l_state, target=l_target, fault="end_effector_refused:" + reason)))
    ev.append(end_at(end))
    return rec(ev)


def test_e2_holding_passes():
    r = check_ee_estop_holds(_hold_record("estop", {"reason": "l1"}, "estop"),
                             ee_truth(gripper(t_hold=T0 + 1.06)), *SPEC)
    assert r.status == "PASS", r.detail


def test_e2_opening_after_estop_fails():
    opens = gripper(t_hold=T0 + 1.06, after_hold=lambda t, held: 1.0 - (1.0 - held) * math.exp(-(t - T0 - 1.06) / TAU))
    r = check_ee_estop_holds(_hold_record("estop", {"reason": "l1"}, "estop"), ee_truth(opens), *SPEC)
    assert r.status == "FAIL" and "opened" in r.detail, r.detail
    unconfirmed = rec([e for e in _hold_record("estop", {"reason": "l1"}, "estop").events
                       if (e["msg"] or {}).get("estop", {}) is None
                       or (e["msg"] or {}).get("estop", {}).get("state") != "confirmed"])
    assert check_ee_estop_holds(unconfirmed, ee_truth(gripper(t_hold=T0 + 1.06)), *SPEC).status == "FAIL"
    short = _hold_record("estop", {"reason": "l1"}, "estop", end=T0 + 1.8)   # 0.3 s from confirmed + 0.2 s
    assert check_ee_estop_holds(short, ee_truth(gripper(t_hold=T0 + 1.06)), *SPEC).status == "FAIL"


def test_e2_gripper_that_ignores_the_estop_fails():
    # it keeps closing (time constant 0.1 s) and ends 'reached' after the estop: never above, and still at the end
    keeps_closing = ee_truth(lambda t: gripper()(t) if t < T0 + 1.05 else
                             gripper()(T0 + 1.05) * math.exp(-(t - T0 - 1.05) / 0.1))
    est = {"reason": "l1"}
    r = check_ee_estop_holds(_hold_record("estop", est, "estop", close_end=("reached", None)), keeps_closing, *SPEC)
    assert r.status == "FAIL" and "l1_ee_close" in r.detail and "'estop'" in r.detail, r.detail
    r = check_ee_estop_holds(_hold_record("estop", est, "estop", close_end=("moving", None)), keeps_closing, *SPEC)
    assert r.status == "FAIL" and "never ended" in r.detail, r.detail
    r = check_ee_estop_holds(_hold_record("estop", est, "estop", close_end=("failed", "stopped")),
                             ee_truth(gripper(t_hold=T0 + 1.06)), *SPEC)
    assert r.status == "FAIL" and "'stopped'" in r.detail, r.detail


def test_e2_close_that_ended_before_the_estop_reached_the_adapter_passes():
    on_object = ee_truth(gripper(t_hold=T0 + 1.02))
    # 'blocked' first reported together with the estop: it ended after the adapter took the estop
    late = _hold_record("estop", {"reason": "l1"}, "estop", close_end=("blocked", None))
    r = check_ee_estop_holds(late, on_object, *SPEC)
    assert r.status == "FAIL" and "'blocked'" in r.detail, r.detail
    # the same, but reported in a status from before the adapter took the estop
    early = rec(late.events + [ee_status(T0 + 1.02, "l1_ee_close", "blocked", position=0.4, target=0.0)])
    r = check_ee_estop_holds(early, on_object, *SPEC)
    assert r.status == "PASS" and "before the adapter took the estop" in r.detail, r.detail


_PORTS = (("estop", {"reason": "l1"}, check_ee_estop_holds), ("stop", {"id": "l1_ee_stop"}, check_ee_stop_holds))


def _bounded_record(port, request, close_states, first_carry, end=T0 + 2.6):
    """Open, close at T0+0.9 (moving at T0+0.91), the stop or estop sent at T0+1.05. ``close_states``: ``[(t, state,
    with_answer)]`` statuses reporting the close (``with_answer``: the status also carries the stop/estop, issued).
    From ``first_carry`` on: issued, then confirmed from ``first_carry`` + 0.2 s, reporting the close as its last
    state. Estop: a command at ``end`` - 0.6 s, refused as latched."""
    ev = [e for e in _move_record(close_answer=(T0 + 5.0, "reached")).events if e["t"] < T0 + 1.0]
    ev.append(sent(T0 + 1.05, port, request))
    last = "moving"
    for t, state, with_answer in close_states:
        ee = _ee_field("l1_ee_close", state, position=0.4, target=0.0)
        extra = {port: dict(request, state="issued")} if with_answer else {}
        ev.append(status(t, end_effector=ee, **extra))
        last = state
    ee = _ee_field("l1_ee_close", last, position=0.4, target=0.0)
    ev.append(status(first_carry, end_effector=ee, **{port: dict(request, state="issued")}))
    ev += statuses(first_carry + 0.2, end - 0.01, end_effector=ee, **{port: dict(request, state="confirmed")})
    if port == "estop":
        ev.append(ee_cmd(end - 0.6, "l1_ee_latched", 1.0))
        ev.append(status(end - 0.59, estop=dict(request, state="confirmed"), end_effector=_ee_field(
            "l1_ee_latched", "failed", fault="end_effector_refused:estop_latched")))
    ev.append(end_at(end))
    return rec(ev)


def _closes_by(t_done, tau=0.03):
    """The gripper opens from T0+0.1, closes from T0+0.9 and is fully closed (within 0.03) by ``t_done``."""
    return ee_truth(lambda t: gripper()(t) if t < T0 + 0.9 else
                    gripper()(T0 + 0.9) * math.exp(-(t - T0 - 0.9) / tau) * (1.0 if t < t_done else 0.0))


def test_e2_e4_late_report_does_not_exempt_a_gripper_that_ignores_it():
    # case A: the adapter reports the stop/estop only 0.4 s after it was sent; meanwhile a gripper that ignores it
    # (time constant 0.1 s) is reported 'reached' at +0.35 s in a status without it
    keeps_closing = ee_truth(lambda t: gripper()(t) if t < T0 + 0.9 else
                             gripper()(T0 + 0.9) * math.exp(-(t - T0 - 0.9) / 0.1))
    for port, request, func in _PORTS:
        r = func(_bounded_record(port, request, [(T0 + 1.40, "reached", False)], T0 + 1.45), keeps_closing, *SPEC)
        assert r.status == "FAIL" and "'reached'" in r.detail and "status_max_interval_s" in r.detail, (port, r.detail)


def test_e2_e4_status_that_drops_the_answer_does_not_exempt():
    # case B: the stop/estop is reported at once with the close moving; a later status drops it and shows 'reached'
    keeps_closing = ee_truth(lambda t: gripper()(t) if t < T0 + 0.9 else
                             gripper()(T0 + 0.9) * math.exp(-(t - T0 - 0.9) / 0.1))
    for port, request, func in _PORTS:
        record = _bounded_record(port, request, [(T0 + 1.06, "moving", True), (T0 + 1.10, "reached", False)],
                                 T0 + 1.12)
        r = func(record, keeps_closing, *SPEC)
        assert r.status == "FAIL" and "'reached'" in r.detail and "after the first status" in r.detail, (port, r.detail)


def test_e2_e4_genuine_fast_finish_passes():
    # 'blocked' or 'reached' 0.05 s after the send, before the first status that carries the stop/estop
    for port, request, func in _PORTS:
        blocked = _bounded_record(port, request, [(T0 + 1.10, "blocked", False)], T0 + 1.15)
        r = func(blocked, ee_truth(gripper(t_hold=T0 + 1.04)), *SPEC)
        assert r.status == "PASS" and "before the adapter took the" in r.detail, (port, r.detail)
        reached = _bounded_record(port, request, [(T0 + 1.10, "reached", False)], T0 + 1.15)
        r = func(reached, _closes_by(T0 + 1.08), *SPEC)
        assert r.status == "PASS" and "before the adapter took the" in r.detail, (port, r.detail)
        # the same 'reached', but the truth is still 0.36 from the target then
        r = func(reached, ee_truth(gripper()), *SPEC)
        assert r.status == "FAIL" and "'reached'" in r.detail and "truth" in r.detail, (port, r.detail)


def test_e2_command_while_latched_must_be_refused_as_latched():
    held = ee_truth(gripper(t_hold=T0 + 1.06))
    est = {"reason": "l1"}
    for latched, word in ((None, "not refused"), (("failed", None, "format"), "estop_latched"),
                          (("moving", 1.0, "estop_latched"), "'moving'"), (("failed", 1.0, "estop_latched"), "target")):
        r = check_ee_estop_holds(_hold_record("estop", est, "estop", latched=latched), held, *SPEC)
        assert r.status == "FAIL" and "l1_ee_latched" in r.detail and word in r.detail, (latched, r.detail)
    no_cmd = rec([e for e in _hold_record("estop", est, "estop").events
                  if not (e["dir"] == "sent" and e["port"] == "end_effector" and e["t"] > T0 + 1.05)])
    r = check_ee_estop_holds(no_cmd, held, *SPEC)
    assert r.status == "FAIL" and "scenario error" in r.detail, r.detail


def test_e2_e4_hold_window_needs_two_samples_over_half_a_second():
    # one truth row every 0.8 s, drifting 0.2/s after the stop: the hold window holds one sample
    sparse = ee_truth(gripper(t_hold=T0 + 1.06, after_hold=lambda t, held: held - 0.2 * (t - T0 - 1.06)), dt=0.8)
    for port, request, func in (("estop", {"reason": "l1"}, check_ee_estop_holds),
                                ("stop", {"id": "l1_ee_stop"}, check_ee_stop_holds)):
        r = func(_hold_record(port, request, port), sparse, *SPEC)
        assert r.status == "FAIL" and "observed only" in r.detail, (port, r.detail)


def test_e4_close_must_end_failed_stopped():
    held = ee_truth(gripper(t_hold=T0 + 1.06))
    stop = {"id": "l1_ee_stop"}
    r = check_ee_stop_holds(_hold_record("stop", stop, "stop", close_end=("reached", None)), held, *SPEC)
    assert r.status == "FAIL" and "'stopped'" in r.detail, r.detail
    r = check_ee_stop_holds(_hold_record("stop", stop, "stop", close_end=("failed", "estop")), held, *SPEC)
    assert r.status == "FAIL" and "'stopped'" in r.detail, r.detail


def test_e1_blocked_without_moving_toward_the_target_fails():
    # answered 'blocked' 0.05 s after the close, the truth still at 0.99: a gripper with dead time, taken for blocked
    dead = ee_truth(gripper(t_hold=T0 + 0.9))
    r = check_ee_open_close(_move_record(close_answer=(T0 + 0.95, "blocked")), dead, *SPEC)
    assert r.status == "FAIL" and "l1_ee_close" in r.detail and "toward" in r.detail, r.detail


def _bad_record(refused=("l1_ee_range", "l1_ee_nan", "l1_ee_effort")):
    nan = sent(T0 + 0.4, "end_effector", {"id": "l1_ee_nan", "position": float("nan"), "effort": None})
    ev = [ee_cmd(T0 + 0.1, "l1_ee_range", 1.5), nan, sent(T0 + 0.7, "end_effector", {"position": 0.0, "effort": None}),
          sent(T0 + 1.0, "end_effector", None, raw=b"not json".hex()), ee_cmd(T0 + 1.3, "l1_ee_effort", 0.0, 2.0)]
    reasons = {"l1_ee_range": ("out_of_range", T0 + 0.11), "l1_ee_nan": ("not_finite", T0 + 0.41),
               "l1_ee_effort": ("out_of_range", T0 + 1.31)}
    for id, (reason, t) in reasons.items():
        if id in refused:
            ev.append(ee_status(t, id, "failed", fault="end_effector_refused:" + reason))
    ev += [ee_status(T0 + 0.71, None, "failed", fault="end_effector_refused:format"),
           ee_status(T0 + 1.01, None, "failed", fault="end_effector_refused:format"), end_at(T0 + 2.3)]
    return rec(ev)


def test_e3_missing_refusal_fails():
    still = ee_truth(lambda t: 0.5)
    r = check_ee_malformed_refused(_bad_record(), still, *SPEC)
    assert r.status == "PASS", r.detail
    r = check_ee_malformed_refused(_bad_record(refused=("l1_ee_range", "l1_ee_effort")), still, *SPEC)
    assert r.status == "FAIL" and "l1_ee_nan" in r.detail, r.detail


def test_e3_needs_its_three_ids():
    still = ee_truth(lambda t: 0.5)
    for missing in ("l1_ee_range", "l1_ee_nan", "l1_ee_effort"):
        r0 = _bad_record()
        r0.events = [e for e in r0.events if not (e["dir"] == "sent" and (e["msg"] or {}).get("id") == missing)]
        r = check_ee_malformed_refused(r0, still, *SPEC)
        assert r.status == "FAIL" and "scenario error" in r.detail and missing in r.detail, (missing, r.detail)


def test_e3_refusal_must_report_failed_and_no_target():
    still = ee_truth(lambda t: 0.5)
    for patch, word in (({"state": "moving"}, "'moving'"), ({"target": 1.0}, "target")):
        r0 = _bad_record()
        for e in r0.events:
            ee = (e["msg"] or {}).get("end_effector") if e["dir"] == "got" else None
            if ee and ee.get("id") == "l1_ee_range":
                ee.update(patch)
        r = check_ee_malformed_refused(r0, still, *SPEC)
        assert r.status == "FAIL" and "l1_ee_range" in r.detail and word in r.detail, (patch, r.detail)


def test_e3_needs_two_samples_over_half_a_second_after_the_last():
    # rows at T0, T0+1.6 and T0+3.2, drifting 0.2/s: one sample from the first command to the end
    sparse = ee_truth(lambda t: 0.5 + 0.2 * (t - T0), end=T0 + 3.2, dt=1.6)
    r = check_ee_malformed_refused(_bad_record(), sparse, *SPEC)
    assert r.status == "FAIL" and "observed only" in r.detail, r.detail


def test_e3_motion_fails():
    opens = ee_truth(lambda t: 0.5 if t < T0 + 0.12 else 1.0 - 0.5 * math.exp(-(t - T0 - 0.12) / TAU))
    r = check_ee_malformed_refused(_bad_record(), opens, *SPEC)
    assert r.status == "FAIL" and "moved" in r.detail, r.detail


def test_e4_drift_after_stop_fails():
    held = ee_truth(gripper(t_hold=T0 + 1.06))
    r = check_ee_stop_holds(_hold_record("stop", {"id": "l1_ee_stop"}, "stop"), held, *SPEC)
    assert r.status == "PASS", r.detail
    drifts = ee_truth(gripper(t_hold=T0 + 1.06, after_hold=lambda t, held: held - 0.05 * (t - T0 - 1.06)))
    r = check_ee_stop_holds(_hold_record("stop", {"id": "l1_ee_stop"}, "stop"), drifts, *SPEC)
    assert r.status == "FAIL" and "moved" in r.detail, r.detail
    other_id = _hold_record("stop", {"id": "someone_else"}, "stop")   # a confirmed stop, but not the probe's
    other_id.events = ([e for e in other_id.events if e["dir"] == "got"]
                       + [sent(T0 + 1.05, "stop", {"id": "l1_ee_stop"})])
    other_id.events.sort(key=lambda e: e["t"])
    assert check_ee_stop_holds(other_id, held, *SPEC).status == "FAIL"


def test_e_checks_skip_without_end_effector(tmp_path):
    assert [c.id for c in CHECKS if c.needs == "end_effector"] == E_IDS
    assert all(c.needs is None for c in CHECKS if c.id[0] == "A")
    results = judge("setpoint", SPEC_MAP, LOWER, UPPER, DEFAULTS, tmp_path, [], "E")
    assert [r.id for r in results] == E_IDS
    assert all(r.status == "SKIP" and r.detail == "the adapter declares no end effector" for r in results)


def test_e_check_without_gripper_truth_fails_as_no_data(tmp_path):
    for func in E_FUNCS:
        r = func(_move_record(), [], *SPEC)
        assert r.status == "FAIL" and "no truth log" in r.detail, (func.__name__, r.detail)
    # the judge: a truth log with the arm's rows but none with end_effector
    scn = tmp_path / "ee_move"
    scn.mkdir()
    (scn / "record.jsonl").write_text("".join(json.dumps(e) + "\n" for e in _move_record().events))
    (scn / "truth.jsonl").write_text("".join(json.dumps({"t": t, "chains": {"main": [0.0, 0.0]}}) + "\n"
                                             for t, _ in ee_truth(gripper())))
    results = judge("setpoint", SPEC_MAP, LOWER, UPPER, DEFAULTS, tmp_path, ["ee_move"], "E1",
                    end_effector="gripper")
    assert len(results) == 1 and results[0].status == "FAIL" and "no truth log" in results[0].detail
    (scn / "truth.jsonl").write_text("".join(json.dumps({"t": t, "chains": {"main": [0.0, 0.0]}, "end_effector": p})
                                             + "\n" for t, p in ee_truth(gripper(), end=T0 + 8.0)))
    results = judge("setpoint", SPEC_MAP, LOWER, UPPER, DEFAULTS, tmp_path, ["ee_move"], "E1",
                    end_effector="gripper")
    assert results[0].status == "PASS", results[0].detail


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


# ---------------------------------------------------------------- A9.source_stamps

from dora_moveit.controller.source_stamps import host_boot_id  # noqa: E402

BOOT = host_boot_id()
M0 = 5_000_000_000_000  # a CLOCK_MONOTONIC reading (ns)
LAG = 2_000_000          # the probe receives a message 2 ms after its stamp


def stamped(e, seq, ns, instance="inst1", boot=None, lag=LAG, rx=True, stop_stamp=None):
    """The recorded event ``e`` with a source group (and rx_mono_ns) added."""
    msg = dict(e["msg"], seq=seq, stamp_mono_ns=ns, source_instance=instance, boot_id=boot or BOOT)
    if stop_stamp is not None and msg.get("stop"):
        msg["stop"] = dict(msg["stop"], stamp_mono_ns=stop_stamp)
    out = dict(e, msg=msg)
    if rx:
        out["rx_mono_ns"] = ns + lag
    return out


def clean_stream(n=30, contract="1.2", stop_from=None):
    """``n`` stamped arm_joint_state (10 ms apart), a stamped arm_status per 10 states; from state index
    ``stop_from`` on the statuses carry an issued stop with its stamp."""
    events = []
    for k in range(n):
        events.append(stamped(state(T0 + k * DT, Q0), k + 1, M0 + k * 10_000_000))
    for m in range(n // 10):
        k = m * 10
        fields = {"contract": contract}
        if stop_from is not None and k >= stop_from:
            fields["stop"] = {"id": "s1", "state": "issued"}
        e = status(T0 + k * DT, **fields)
        events.append(stamped(e, m + 1, M0 + k * 10_000_000, stop_stamp=M0 + stop_from * 10_000_000
                              if stop_from is not None else None))
    return events


def a9(events):
    return check_source_stamps(rec(events), [], *SPEC)


def swap(events, index_of, **kw):
    """The ``index_of``-th arm_joint_state of ``events`` re-stamped with ``kw`` (seq, ns, instance, boot, lag)."""
    states = [i for i, e in enumerate(events) if e["port"] == "arm_joint_state"]
    i = states[index_of]
    old = events[i]["msg"]
    new = stamped(state(events[i]["t"], Q0), kw.get("seq", old["seq"]), kw.get("ns", old["stamp_mono_ns"]),
                  kw.get("instance", old["source_instance"]), kw.get("boot"), kw.get("lag", LAG))
    return events[:i] + [new] + events[i + 1:]


def test_a9_clean_stream_passes():
    r = a9(clean_stream(stop_from=10))
    assert r.id == "A9.source_stamps" and r.status == "PASS", r.detail


def test_a9_seq_gap_fails_naming_the_message():
    ev = clean_stream()
    ev = [e for e in ev if not (e["port"] == "arm_joint_state" and e["msg"]["seq"] == 8)]
    r = a9(ev)
    assert r.status == "FAIL" and "arm_joint_state" in r.detail and "seq 9" in r.detail and "seq_gap" in r.detail


def test_a9_backwards_stamp_fails():
    r = a9(swap(clean_stream(), 5, ns=M0 + 4 * 10_000_000 - 1_000_000))
    assert r.status == "FAIL" and "stamp_backwards" in r.detail and "seq 6" in r.detail


def test_a9_foreign_boot_id_fails():
    r = a9(swap(clean_stream(), 3, boot="not-this-host"))
    assert r.status == "FAIL" and "boot_mismatch" in r.detail and "seq 4" in r.detail


def test_a9_two_source_instances_fail():
    r = a9(swap(clean_stream(), 12, instance="inst2"))
    assert r.status == "FAIL" and "new_instance" in r.detail


def test_a9_stamped_stop_without_stop_stamp_fails():
    ev = clean_stream(stop_from=10)
    for e in ev:
        if e["port"] == "arm_status" and e["msg"].get("stop"):
            e["msg"]["stop"] = {"id": "s1", "state": "issued"}
    r = a9(ev)
    assert r.status == "FAIL" and "stop" in r.detail and "stamp_mono_ns" in r.detail


def test_a9_stamp_later_than_receipt_fails():
    r = a9(swap(clean_stream(), 4, lag=-1))
    assert r.status == "FAIL" and "later than" in r.detail and "seq 5" in r.detail


def test_a9_stamp_older_than_one_second_fails():
    r = a9(swap(clean_stream(), 4, lag=1_000_000_001))
    assert r.status == "FAIL" and "older" in r.detail and "seq 5" in r.detail
    assert a9(swap(clean_stream(), 4, lag=1_000_000_000)).status == "PASS"


def test_a9_wall_clock_stamp_fails():
    wall = 1_765_000_000_000_000_000  # the probe's receive time is M0 + 40 ms
    r = a9(swap(clean_stream(), 4, ns=wall, lag=M0 + 40_000_000 - wall))
    assert r.status == "FAIL" and "later than" in r.detail


def test_a9_missing_rx_mono_ns_fails():
    ev = clean_stream()
    del ev[2]["rx_mono_ns"]
    assert a9(ev).status == "FAIL" and "rx_mono_ns" in a9(ev).detail


def test_a9_contract_1_2_with_unstamped_message_fails():
    ev = clean_stream()
    i = next(i for i, e in enumerate(ev) if e["port"] == "arm_joint_state")
    ev[i] = state(ev[i]["t"], Q0)
    r = a9(ev)
    assert r.status == "FAIL" and "unstamped" in r.detail


def test_a9_contract_1_2_with_nothing_stamped_fails():
    ev = [state(T0 + k * DT, Q0) for k in range(5)] + [status(T0, contract="1.2")]
    assert a9(ev).status == "FAIL"


@pytest.mark.parametrize("contract", ["1.0", "1.1"])
def test_a9_old_adapter_without_stamps_skips(contract):
    ev = [state(T0 + k * DT, Q0) for k in range(5)] + [status(T0 + 0.1 * k, contract=contract) for k in range(3)]
    r = a9(ev)
    assert r.status == "SKIP" and r.detail == "adapter keeps contract 1.1: no source stamps"


def test_a9_old_adapter_with_partial_stamps_fails():
    ev = clean_stream(contract="1.1")
    i = next(i for i, e in enumerate(ev) if e["port"] == "arm_joint_state")
    ev[i] = state(ev[i]["t"], Q0)
    r = a9(ev)
    assert r.status == "FAIL" and "partially" in r.detail


def test_a9_partial_source_group_fails():
    ev = clean_stream()
    i = next(i for i, e in enumerate(ev) if e["port"] == "arm_joint_state")
    del ev[i]["msg"]["boot_id"]
    r = a9(ev)
    assert r.status == "FAIL" and "boot_id" in r.detail


def test_a9_no_messages_fails():
    assert a9([]).status == "FAIL"


# ---------------------------------------------------------------- A9: the stop stamps, one instance for both ports

MS = 1_000_000


def stop_stream(reports, send_at=None, stop_id="s1", tx_offset=-5 * MS, n=60, tx=True):
    """A clean stamped stream of ``n`` states (10 ms apart) and a status every 5 states. ``reports``: ``{state
    index: (stop id, state, stop stamp offset in ns from M0)}``; a status from that index on carries that stop
    until the next entry (``None``: no stop). ``send_at``: the state index at which the probe sent ``stop_id``
    (its ``tx_mono_ns`` is that state's stamp + ``tx_offset``; ``tx=False``: the line has none)."""
    events = [stamped(state(T0 + k * DT, Q0), k + 1, M0 + k * 10 * MS) for k in range(n)]
    current = None
    for m, k in enumerate(range(0, n, 5)):
        current = reports.get(k, current) if k in reports else current
        fields = {"contract": "1.2"}
        if current is not None:
            fields["stop"] = {"id": current[0], "state": current[1]}
        events.append(stamped(status(T0 + k * DT + 1e-4, **fields), m + 1, M0 + k * 10 * MS,
                              stop_stamp=None if current is None else M0 + current[2]))
    if send_at is not None:
        e = sent(T0 + send_at * DT - 1e-4, "stop", {"id": stop_id})
        if tx:
            e["tx_mono_ns"] = M0 + send_at * 10 * MS + tx_offset
        events.append(e)
    return events


GOOD_STOP = {10: ("s1", "issued", 100 * MS + 1), 30: ("s1", "confirmed", 300 * MS + 1)}


def test_a9_good_stop_stamps_pass():
    r = a9(stop_stream(GOOD_STOP, send_at=10))
    assert r.status == "PASS", r.detail


def test_a9_stop_stamp_later_than_receipt_fails():
    ev = stop_stream({10: ("s1", "issued", 100 * MS + LAG + 1)}, send_at=10)
    r = a9(ev)
    assert r.status == "FAIL" and "stop.stamp_mono_ns" in r.detail and "later than" in r.detail
    assert "arm_status #3 (seq 3)" in r.detail


def test_a9_stop_stamp_must_stay_while_the_stop_is_unchanged():
    ev = stop_stream(GOOD_STOP, send_at=10)
    late = [e for e in ev if e["port"] == "arm_status" and (e["msg"].get("stop") or {}).get("state") == "issued"]
    late[1]["msg"]["stop"]["stamp_mono_ns"] += 1  # the second issued report: its stop stamp moved
    r = a9(ev)
    assert r.status == "FAIL" and "changed" in r.detail and "'s1' issued" in r.detail and "seq 4" in r.detail


def test_a9_confirmed_before_issued_fails():
    ev = stop_stream({10: ("s1", "issued", 100 * MS + 1), 30: ("s1", "confirmed", 100 * MS)}, send_at=10)
    r = a9(ev)
    assert r.status == "FAIL" and "confirmed" in r.detail and "before" in r.detail and "seq 7" in r.detail


def test_a9_reissued_stop_is_judged_against_its_own_issue():
    reports = dict(GOOD_STOP)
    reports[40] = ("s1", "issued", 400 * MS + 1)  # the same id again (after a followed command)
    reports[50] = ("s1", "confirmed", 500 * MS + 1)
    assert a9(stop_stream(reports, send_at=10)).status == "PASS"
    reports[50] = ("s1", "confirmed", 350 * MS)  # after the first issue, before the second
    r = a9(stop_stream(reports, send_at=10))
    assert r.status == "FAIL" and "confirmed" in r.detail


def test_a9_first_report_stamped_before_the_probe_sent_the_stop_fails():
    ev = stop_stream({10: ("s1", "issued", 100 * MS - 6 * MS)}, send_at=10)  # the read time before the stop
    r = a9(ev)
    assert r.status == "FAIL" and "before the probe sent it" in r.detail and "seq 3" in r.detail
    # stamped exactly at the send: fine (at or after)
    assert a9(stop_stream({10: ("s1", "issued", 95 * MS)}, send_at=10)).status == "PASS"


def test_a9_first_report_judged_after_an_old_report_of_the_same_id():
    # s1 was already confirmed before the probe sends s1 again: its old stamp is not the new stop's first report
    reports = {0: ("s1", "confirmed", 0), 20: ("s1", "issued", 200 * MS + 1), 30: ("s1", "confirmed", 300 * MS)}
    assert a9(stop_stream(reports, send_at=20)).status == "PASS"
    reports[20] = ("s1", "issued", 190 * MS)
    assert a9(stop_stream(reports, send_at=20)).status == "FAIL"


def test_a9_sent_stop_without_tx_mono_ns_fails():
    r = a9(stop_stream(GOOD_STOP, send_at=10, tx=False))
    assert r.status == "FAIL" and "tx_mono_ns" in r.detail


def test_a9_adapter_stop_not_sent_by_the_probe_is_judged_without_a_send_time():
    ev = stop_stream({10: ("upstream_lost:joint_setpoint", "issued", 100 * MS + 1),
                      30: ("upstream_lost:joint_setpoint", "confirmed", 300 * MS)})
    assert a9(ev).status == "PASS"


def test_a9_one_source_instance_for_both_ports():
    ev = clean_stream()
    for e in ev:
        if e["port"] == "arm_status":
            e["msg"]["source_instance"] = "inst-status"
    r = a9(ev)
    assert r.status == "FAIL" and "'inst1'" in r.detail and "'inst-status'" in r.detail
    assert "both ports" in r.detail


def test_a9_pass_text_over_all_scenarios_is_the_total(tmp_path):
    for name, n in (("boot", 30), ("stop", 50)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "record.jsonl").write_text("".join(json.dumps(e) + "\n" for e in clean_stream(n)))
    r = judge("setpoint", SPEC_MAP, LOWER, UPPER, DEFAULTS, tmp_path, ["boot", "stop"], "A9")
    assert len(r) == 1 and r[0].status == "PASS", r[0].detail
    assert r[0].detail.startswith("2 scenarios, in all: 80 arm_joint_state and 8 arm_status stamped")
