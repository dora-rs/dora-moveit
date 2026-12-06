"""SetpointAdapterCore: the setpoint-mode adapter's state machine, driven by a fake clock (no dora)."""

import math

import numpy as np
import pytest

from dora_moveit.controller.adapter_core import AdapterCommand, SetpointAdapterCore
from dora_moveit.controller.messages import (
    CONTRACT_VERSION,
    DEFAULTS,
    Ack,
    ChainTarget,
    EstopState,
    Setpoint,
)

NAMES = ("j1", "j2", "j3", "j4")
SPEC = {"main": NAMES}
LOWER = {"main": np.array([-2.8, -1.5, -2.2, -2.0])}
UPPER = {"main": np.array([2.8, 2.0, 1.2, 2.6])}
Q0 = np.array([0.3, -0.4, 0.6, 0.0])
MOVING = {"main": np.full(4, 0.5)}
STILL = {"main": np.zeros(4)}
UNKNOWN = {"main": None}


def sp(q, expires_in=0.1, seq=1, names=NAMES, chain="main"):
    return Setpoint(seq, expires_in, {chain: ChainTarget(tuple(names), tuple(float(x) for x in q))})


@pytest.fixture
def core():
    return SetpointAdapterCore(SPEC, LOWER, UPPER)


@pytest.fixture
def core_with_state(core):
    core.on_state({"main": Q0}, UNKNOWN, 0.0)
    return core


def _hold_at(c, q):
    return c.kind == "hold" and c.target is not None and np.allclose(c.target["main"], q)


def test_no_command_before_state_and_hold_after(core):
    assert core.command(0.0) == AdapterCommand("hold", None)
    core.on_state({"main": Q0}, {"main": None}, 0.0)
    c = core.command(0.01)
    assert c.kind == "hold" and np.allclose(c.target["main"], Q0)
    # later measurements do not move the hold target: it stays at the first measured position
    core.on_state({"main": Q0 + 0.01}, UNKNOWN, 0.02)
    assert _hold_at(core.command(0.02), Q0)


def test_status_fields_at_start(core_with_state):
    s = core_with_state.status(0.5)
    assert s.stamp == 0.5 and s.contract == CONTRACT_VERSION and s.mode == "setpoint" and s.timing is None
    assert s.enabled is True and s.execution is None
    assert s.estop is None and s.stop is None and s.release is None and s.fault is None
    assert core_with_state.status(0.5, mode="trajectory", enabled=False).enabled is False


def test_valid_setpoint_tracks(core_with_state):
    core = core_with_state
    core.on_setpoint(sp(Q0 + 0.1, expires_in=1.0), 1.0)
    c = core.command(1.5)
    assert c.kind == "track" and np.allclose(c.target["main"], Q0 + 0.1)


def test_setpoint_names_matched_not_positions(core_with_state):
    core = core_with_state
    target = Q0 + np.array([0.1, 0.2, 0.3, 0.4])
    order = [3, 1, 0, 2]
    core.on_setpoint(sp(target[order], expires_in=1.0, names=[NAMES[i] for i in order]), 1.0)
    assert np.allclose(core.command(1.0).target["main"], target)


def test_expired_setpoint_holds_measured(core_with_state):
    core = core_with_state
    core.on_setpoint(sp(Q0 + 0.1, expires_in=0.1), 1.0)
    assert core.command(1.05).kind == "track"
    core.on_state({"main": Q0 + 0.04}, {"main": None}, 1.15)
    c = core.command(1.15)
    assert c.kind == "hold" and np.allclose(c.target["main"], Q0 + 0.04)
    # the hold target is the position at expiry, not later measurements
    core.on_state({"main": Q0 + 0.05}, UNKNOWN, 1.2)
    assert _hold_at(core.command(1.2), Q0 + 0.04)
    assert core.status(1.2).fault is None


def test_expiry_uses_the_setpoint_expires_in(core_with_state):
    core = core_with_state
    core.on_setpoint(sp(Q0 + 0.1, expires_in=0.5), 1.0)
    assert core.command(1.45).kind == "track"
    assert core.command(1.51).kind == "hold"


def test_stop_issued_then_confirmed_when_still(core_with_state):
    core = core_with_state
    core.on_setpoint(sp(Q0 + 0.5, expires_in=10.0), 1.0)
    core.on_state({"main": Q0 + 0.02}, MOVING, 1.05)
    core.on_stop("s1", 1.1)
    assert _hold_at(core.command(1.1), Q0 + 0.02)
    assert core.status(1.1).stop == Ack("s1", "issued")
    core.on_state({"main": Q0 + 0.03}, MOVING, 1.2)
    assert core.status(1.2).stop == Ack("s1", "issued")
    still_v = {"main": np.full(4, 0.5 * DEFAULTS.stop_velocity)}
    core.on_state({"main": Q0 + 0.03}, still_v, 1.3)
    assert core.status(1.3).stop == Ack("s1", "confirmed")
    assert _hold_at(core.command(1.3), Q0 + 0.02)
    # confirmed is final, even after the stop timeout
    assert core.status(1.1 + DEFAULTS.stop_confirm_timeout_s + 1.0).stop == Ack("s1", "confirmed")


def test_stop_confirmed_by_position_when_velocity_unknown(core_with_state):
    core = core_with_state
    core.on_stop("s1", 1.0)
    q = Q0 + 0.1
    t = 1.0
    # still positions, but not yet for a whole window
    while t < 1.0 + DEFAULTS.still_window_s - 0.05:
        core.on_state({"main": q + 0.0005 * (t - 1.0)}, UNKNOWN, t)
        t = round(t + 0.01, 6)
    assert core.status(t).stop == Ack("s1", "issued")
    while t <= 1.0 + DEFAULTS.still_window_s + 0.01:
        core.on_state({"main": q + 0.0005 * (t - 1.0)}, UNKNOWN, t)
        t = round(t + 0.01, 6)
    assert core.status(t).stop == Ack("s1", "confirmed")


def test_unknown_velocity_moving_is_not_still(core_with_state):
    core = core_with_state
    core.on_stop("s1", 1.0)
    for k in range(40):  # 0.4 s, moving 0.001 rad per 10 ms: 0.02 rad per window
        core.on_state({"main": Q0 + 0.01 + 0.001 * k}, UNKNOWN, 1.0 + 0.01 * k)
    assert core.status(1.4).stop == Ack("s1", "issued")


def test_stop_failed_when_never_still(core_with_state):
    core = core_with_state
    core.on_stop("s1", 1.0)
    t, k = 1.0, 0
    while t <= 1.0 + DEFAULTS.stop_confirm_timeout_s - 0.01:
        core.on_state({"main": Q0 + 0.01 * k}, MOVING, t)
        k, t = k + 1, round(t + 0.01, 6)
    assert core.status(t).stop == Ack("s1", "issued")
    core.on_state({"main": Q0 + 0.01 * k}, MOVING, 1.0 + DEFAULTS.stop_confirm_timeout_s + 0.05)
    assert core.status(1.0 + DEFAULTS.stop_confirm_timeout_s + 0.05).stop == Ack("s1", "failed")
    # failed is final: becoming still later does not change it
    core.on_state({"main": Q0}, STILL, 4.0)
    assert core.status(4.0).stop == Ack("s1", "failed")
    assert _hold_at(core.command(4.0), Q0)


def test_estop_latched_ignores_setpoints_until_release(core_with_state):
    core = core_with_state
    core.on_setpoint(sp(Q0 + 0.5, expires_in=10.0), 1.0)
    core.on_state({"main": Q0 + 0.05}, MOVING, 1.05)
    core.on_estop("operator", 1.1)
    c = core.command(1.1)
    assert c.kind == "estop" and np.allclose(c.target["main"], Q0 + 0.05)
    assert core.status(1.1).estop == EstopState("operator", "issued")
    assert core.latched
    # setpoints are ignored while latched, and no fault is reported for them
    core.on_setpoint(sp(Q0 + 0.2, expires_in=10.0, seq=2), 1.2)
    core.on_setpoint(sp(Q0 + 9.0, expires_in=10.0, seq=3), 1.25)
    assert core.command(1.25).kind == "estop"
    assert core.status(1.25).fault is None
    # still -> confirmed
    core.on_state({"main": Q0 + 0.06}, STILL, 1.3)
    assert core.status(1.3).estop == EstopState("operator", "confirmed")
    assert core.command(1.3).kind == "estop"
    # a long time does not clear the latch
    assert core.command(100.0).kind == "estop" and core.latched
    # release: hold the current measured position, done, estop cleared, no resume of the old setpoint
    core.on_release("r1", 100.0)
    assert _hold_at(core.command(100.0), Q0 + 0.06)
    s = core.status(100.0)
    assert s.release == Ack("r1", "done") and s.estop is None and not core.latched
    # a new setpoint after the release is followed
    core.on_setpoint(sp(Q0 + 0.2, expires_in=1.0, seq=4), 100.1)
    assert core.command(100.1).kind == "track"


def test_second_estop_keeps_the_first_reason(core_with_state):
    core = core_with_state
    core.on_estop("first", 1.0)
    core.on_estop("second", 1.1)
    assert core.status(1.1).estop == EstopState("first", "issued")


def test_latching_fault_sets_estop_and_release_clears_it(core_with_state):
    core = core_with_state
    core.on_fault("link_lost", True, 1.0)
    s = core.status(1.0)
    assert s.fault == "link_lost" and s.estop == EstopState("link_lost", "issued")
    assert core.command(1.0).kind == "estop"
    core.on_setpoint(sp(Q0 + 0.1, expires_in=1.0), 1.1)
    assert core.command(1.1).kind == "estop"
    core.on_release("r1", 2.0)
    s = core.status(2.0)
    assert s.fault is None and s.estop is None and s.release == Ack("r1", "done")
    assert _hold_at(core.command(2.0), Q0)


def test_non_latching_fault_is_reported_only(core_with_state):
    core = core_with_state
    core.on_setpoint(sp(Q0 + 0.1, expires_in=1.0), 1.0)
    core.on_fault("tracking", False, 1.1)
    s = core.status(1.1)
    assert s.fault == "tracking" and s.estop is None
    assert core.command(1.1).kind == "track"


def test_release_without_latch_is_done_noop(core_with_state):
    core = core_with_state
    core.on_setpoint(sp(Q0 + 0.1, expires_in=1.0), 1.0)
    before = core.command(1.1)
    core.on_release("r0", 1.1)
    after = core.command(1.1)
    assert before.kind == after.kind == "track" and np.allclose(after.target["main"], Q0 + 0.1)
    s = core.status(1.1)
    assert s.release == Ack("r0", "done") and s.estop is None and s.stop is None and s.fault is None


@pytest.mark.parametrize("bad, reason", [
    (sp(Q0 + np.array([0, 0, 0.7, 0])), "limits"),  # j3 above 1.2
    (sp(np.array([-2.81, 0, 0, 0])), "limits"),
    (sp(np.array([0.1, math.nan, 0, 0])), "not_finite"),
    (sp(np.array([0.1, math.inf, 0, 0])), "not_finite"),
    (sp(Q0[:3], names=NAMES[:3]), "names"),
    (sp(Q0, names=("j1", "j2", "j3", "jX")), "names"),
    (sp(Q0, chain="other"), "names"),
])
def test_out_of_limits_setpoint_refused_not_latched(core_with_state, bad, reason):
    core = core_with_state
    core.on_setpoint(sp(Q0 + 0.1, expires_in=10.0), 1.0)
    core.on_state({"main": Q0 + 0.03}, MOVING, 1.05)
    core.on_setpoint(bad, 1.1)
    s = core.status(1.1)
    assert s.fault == f"setpoint_refused:{reason}"
    assert s.estop is None and not core.latched
    # was tracking -> hold at the current measured position
    assert _hold_at(core.command(1.1), Q0 + 0.03)
    # the next valid setpoint clears the fault and is followed
    core.on_setpoint(sp(Q0 + 0.2, expires_in=1.0, seq=2), 1.2)
    assert core.status(1.2).fault is None
    c = core.command(1.2)
    assert c.kind == "track" and np.allclose(c.target["main"], Q0 + 0.2)


def test_limits_are_inclusive(core_with_state):
    core = core_with_state
    core.on_setpoint(sp(UPPER["main"], expires_in=1.0), 1.0)
    assert core.command(1.0).kind == "track" and core.status(1.0).fault is None


def test_refused_while_holding_keeps_the_hold(core_with_state):
    core = core_with_state
    core.on_state({"main": Q0 + 0.01}, STILL, 0.5)
    core.on_setpoint(sp(np.array([9.0, 0, 0, 0])), 1.0)
    assert _hold_at(core.command(1.0), Q0)
    assert core.status(1.0).fault == "setpoint_refused:limits"


def test_setpoint_after_stop_is_followed_only_once_the_stop_ends(core_with_state):
    core = core_with_state
    core.on_setpoint(sp(Q0 + 0.3, expires_in=10.0), 1.0)
    core.on_state({"main": Q0 + 0.02}, MOVING, 1.05)
    core.on_stop("s1", 1.1)
    # the setpoint from before the stop is not resumed although it has not expired
    assert _hold_at(core.command(1.2), Q0 + 0.02)
    # setpoints that arrive while the stop is issued are dropped
    core.on_setpoint(sp(Q0 + 0.3, expires_in=10.0, seq=2), 1.15)
    core.on_setpoint(sp(Q0 + 0.25, expires_in=10.0, seq=3), 1.25)
    assert _hold_at(core.command(1.25), Q0 + 0.02)
    core.on_state({"main": Q0 + 0.03}, STILL, 1.3)
    assert core.status(1.3).stop == Ack("s1", "confirmed")
    # a setpoint received after the stop ended is followed
    core.on_setpoint(sp(Q0 + 0.25, expires_in=10.0, seq=4), 1.35)
    c = core.command(1.35)
    assert c.kind == "track" and np.allclose(c.target["main"], Q0 + 0.25)


def test_setpoint_after_a_failed_stop_is_followed(core_with_state):
    core = core_with_state
    core.on_stop("s1", 1.0)
    t = 1.0 + DEFAULTS.stop_confirm_timeout_s + 0.01
    core.on_state({"main": Q0 + 0.05}, MOVING, t)
    assert core.status(t).stop == Ack("s1", "failed")
    core.on_setpoint(sp(Q0 + 0.1, expires_in=1.0), t + 0.01)
    assert core.command(t + 0.01).kind == "track"


def test_upstream_lost_is_stop(core_with_state):
    core = core_with_state
    core.on_setpoint(sp(Q0 + 0.3, expires_in=10.0), 1.0)
    core.on_state({"main": Q0 + 0.02}, MOVING, 1.05)
    core.on_upstream_lost("joint_setpoint", 1.1)
    assert _hold_at(core.command(1.1), Q0 + 0.02)
    assert core.status(1.1).stop == Ack("upstream_lost:joint_setpoint", "issued")
    core.on_state({"main": Q0 + 0.02}, STILL, 1.2)
    assert core.status(1.2).stop == Ack("upstream_lost:joint_setpoint", "confirmed")
    core.on_upstream_lost("estop", 1.3)
    assert core.status(1.3).stop == Ack("upstream_lost:estop", "issued")


def test_upstream_lost_of_other_inputs_changes_nothing(core_with_state):
    core = core_with_state
    core.on_setpoint(sp(Q0 + 0.3, expires_in=10.0), 1.0)
    core.on_upstream_lost("tick", 1.1)
    assert core.command(1.1).kind == "track" and core.status(1.1).stop is None


def test_setpoint_arriving_while_the_stop_is_issued_is_dropped(core_with_state):
    # inputs can arrive out of order: a setpoint sent before the stop may reach the adapter after it
    core = core_with_state
    core.on_setpoint(sp(Q0 + 0.3, expires_in=10.0), 1.0)
    core.on_state({"main": Q0 + 0.02}, MOVING, 1.05)
    core.on_stop("s1", 1.1)
    assert core.status(1.1).stop == Ack("s1", "issued")
    core.on_setpoint(sp(Q0 - 0.3, expires_in=10.0, seq=2), 1.12)
    assert _hold_at(core.command(1.12), Q0 + 0.02)  # not followed
    assert core.status(1.12).stop == Ack("s1", "issued")  # and it does not end the stop
    # one the adapter would refuse is dropped too: no fault
    core.on_setpoint(sp(np.array([9.0, 0, 0, 0]), seq=3), 1.14)
    core.refuse("format", 1.15)
    assert core.status(1.15).fault is None
    assert _hold_at(core.command(1.15), Q0 + 0.02)
    core.on_state({"main": Q0 + 0.03}, STILL, 1.2)
    assert core.status(1.2).stop == Ack("s1", "confirmed")
    assert _hold_at(core.command(1.2), Q0 + 0.02)


def test_stop_pending_while_the_stop_is_issued(core_with_state):
    core = core_with_state
    assert not core.stop_pending(1.0)
    core.on_stop("s1", 1.0)
    assert core.stop_pending(1.0)
    core.on_state({"main": Q0}, STILL, 1.05)
    assert not core.stop_pending(1.05)  # confirmed
    core.on_setpoint(sp(Q0 + 0.1, expires_in=1.0), 1.1)
    core.on_stop("s2", 1.2)
    assert core.stop_pending(1.2)
    # failed at the timeout, also without a new measurement
    assert not core.stop_pending(1.2 + DEFAULTS.stop_confirm_timeout_s + 0.01)
    assert core.status(1.2 + DEFAULTS.stop_confirm_timeout_s + 0.01).stop == Ack("s2", "failed")


def test_a_stop_while_latched_keeps_setpoints_dropped_after_release_until_it_ends(core_with_state):
    core = core_with_state
    core.on_estop("op", 1.0)
    core.on_stop("s1", 1.1)
    core.on_release("r1", 1.2)  # still issued: the arm has not been measured since the stop
    core.on_setpoint(sp(Q0 + 0.1, expires_in=1.0), 1.25)
    assert _hold_at(core.command(1.25), Q0)
    core.on_state({"main": Q0}, STILL, 1.3)
    assert core.status(1.3).stop == Ack("s1", "confirmed")
    core.on_setpoint(sp(Q0 + 0.1, expires_in=1.0, seq=2), 1.35)
    assert core.command(1.35).kind == "track"


def test_stop_confirmed_before_newer_setpoint_stays_confirmed(core_with_state):
    core = core_with_state
    core.on_stop("s1", 1.0)
    core.on_state({"main": Q0}, STILL, 1.0)
    assert core.status(1.0).stop == Ack("s1", "confirmed")
    core.on_setpoint(sp(Q0 + 0.1, expires_in=1.0), 1.1)
    assert core.status(1.1).stop == Ack("s1", "confirmed") and core.command(1.1).kind == "track"


# ---------------------------------------------------------------- a re-sent stop (the gate re-sends until answered)

def test_repeated_stop_same_id_keeps_timer_and_hold(core_with_state):
    core = core_with_state
    core.on_setpoint(sp(Q0 + 0.5, expires_in=1.0), 1.0)
    core.on_state({"main": Q0 + 0.02}, MOVING, 1.05)
    core.on_stop("s1", 1.1)
    core.on_state({"main": Q0 + 0.04}, MOVING, 1.3)
    core.on_stop("s1", 1.3)  # re-sent while issued: the hold target and the timeout stay those of the first
    assert _hold_at(core.command(1.3), Q0 + 0.02)
    t = 1.1 + DEFAULTS.stop_confirm_timeout_s + 0.01
    core.on_state({"main": Q0 + 0.05}, MOVING, t)
    assert core.status(t).stop == Ack("s1", "failed")


def test_repeated_stop_after_confirmed_stays_confirmed(core_with_state):
    core = core_with_state
    core.on_stop("s1", 1.0)
    core.on_state({"main": Q0}, STILL, 1.05)
    assert core.status(1.05).stop == Ack("s1", "confirmed")
    core.on_state({"main": Q0 + 0.001}, STILL, 1.1)
    core.on_stop("s1", 1.2)  # late copy of the same stop
    assert core.status(1.2).stop == Ack("s1", "confirmed")
    assert _hold_at(core.command(1.2), Q0)


def test_same_stop_id_after_tracking_or_failure_is_a_new_stop(core_with_state):
    core = core_with_state
    core.on_stop("s1", 1.0)
    core.on_state({"main": Q0}, STILL, 1.05)
    core.on_setpoint(sp(Q0 + 0.3, expires_in=1.0), 1.1)  # followed: the arm no longer holds for s1
    core.on_state({"main": Q0 + 0.02}, MOVING, 1.15)
    core.on_stop("s1", 1.2)  # an id reused by a new stop (for example "malformed_stop")
    assert core.status(1.2).stop == Ack("s1", "issued")
    assert _hold_at(core.command(1.2), Q0 + 0.02)
    # a stop that failed is not repeated either: the same id again is a new stop with a new timeout
    t = 1.2 + DEFAULTS.stop_confirm_timeout_s + 0.01
    core.on_state({"main": Q0 + 0.03}, MOVING, t)
    assert core.status(t).stop == Ack("s1", "failed")
    core.on_stop("s1", t + 0.1)
    assert core.status(t + 0.1).stop == Ack("s1", "issued")
