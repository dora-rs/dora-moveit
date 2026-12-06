"""The probe's scripts, without dora: what is sent when, and how waits move the clock."""

import dataclasses
import math
from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

import numpy as np
import pytest

from dora_moveit.controller.messages import DEFAULTS
from dora_moveit.description.arm import load_arm_description
from dora_moveit.conformance.arm_l1.scenarios import (
    EE_MID_S,
    EE_SCENARIOS,
    MALFORMED_ESTOP,
    MODE_SCENARIOS,
    Arm,
    Ctx,
    End,
    Player,
    Send,
    WaitStatus,
    build,
    offset_target,
    planned_duration,
    script_duration,
    status_pred,
)

REF_ARM = REF_ARM_PACKAGE / "arms" / "ref_arm.arm.yaml"
ARM = Arm.from_description(load_arm_description(REF_ARM))
HOME = np.array([0.3, -0.4, 0.6, 0.0])


def play(actions, statuses=(), until=10.0, dt=0.01):
    """Run a script on a fake clock; ``statuses``: [(t, msg)] delivered at t. Returns [(t, port, payload)]."""
    p, out = Player(actions), []
    p.start(0.0)
    pending = sorted(statuses, key=lambda s: s[0])
    ctx = Ctx(q=HOME.copy())
    for k in range(int(until / dt) + 1):
        t = round(k * dt, 6)
        while pending and pending[0][0] <= t:
            p.on_status(pending.pop(0)[1])
        out += [(t, port, payload) for port, payload in p.poll(t, ctx)]
        if p.done:
            return out, t
    return out, None


def test_offset_target_is_20_percent_capped_at_half_a_radian_toward_the_middle_and_inside_the_limits():
    tgt = offset_target(ARM, HOME)
    rng = ARM.upper - ARM.lower
    assert np.all(tgt >= ARM.lower) and np.all(tgt <= ARM.upper)
    mid = (ARM.lower + ARM.upper) / 2
    assert np.all(np.sign(tgt - HOME) == np.where(HOME <= mid, 1, -1))
    assert np.allclose(np.abs(tgt - HOME), np.minimum(0.2 * rng, 0.5))  # the ref arm's 20 % moves are 0.7-1.1 rad
    edge = ARM.upper - 0.001
    assert np.all(offset_target(ARM, edge) < ARM.upper)


@pytest.mark.parametrize("mode", ["setpoint", "trajectory"])
def test_every_scenario_builds_and_ends(mode):
    for name in MODE_SCENARIOS[mode]:
        acts = build(name, ARM, HOME, mode, DEFAULTS)
        assert isinstance(acts[-1], End), name
        sent, end = play(acts, until=30.0)
        assert end is not None and end <= script_duration(acts) + 0.02, name
        assert planned_duration(name, ARM, mode, DEFAULTS) >= script_duration(acts) - 1e-6, name
        ports = {p for _, p, _ in sent}
        assert ("joint_trajectory" in ports) <= (mode == "trajectory"), name
        assert ("joint_setpoint" in ports) <= (mode == "setpoint"), name


def test_follow_streams_50hz_for_1_5_s_and_ends_at_the_target():
    sent, end = play(build("follow", ARM, HOME, "setpoint", DEFAULTS))
    sps = [(t, pl) for t, port, pl in sent if port == "joint_setpoint"]
    times = [t for t, _ in sps]
    assert times[0] == pytest.approx(0.1) and np.allclose(np.diff(times), 0.02, atol=0.011)
    assert times[-1] - times[0] >= 1.5 - 0.03
    last = np.array(sps[-1][1]["chains"]["main"]["position"])
    assert np.allclose(last, offset_target(ARM, HOME))
    assert end >= times[-1] + 1.0


def test_stop_waits_for_the_answer_then_observes():
    acts = build("stop", ARM, HOME, "setpoint", DEFAULTS)
    confirmed = {"stop": {"id": "l1_stop", "state": "confirmed"}}
    sent, end = play(acts, statuses=[(0.9, confirmed)])
    t_stop = next(t for t, p, _ in sent if p == "stop")
    assert max(t for t, p, _ in sent if p == "joint_setpoint") < t_stop  # no setpoint after the stop
    assert end == pytest.approx(max(0.9, t_stop) + 1.2, abs=0.02)
    sent2, end2 = play(acts)  # never answered: waits the timeout
    assert end2 == pytest.approx(t_stop + DEFAULTS.stop_confirm_timeout_s + 0.2 + 1.2, abs=0.02)


def test_estop_keeps_commanding_then_releases_then_moves_near():
    acts = build("estop", ARM, HOME, "setpoint", DEFAULTS)
    sts = [(1.0, {"estop": {"reason": "l1_estop", "state": "confirmed"}}),
           (2.0, {"release": {"id": "l1_release", "state": "done"}})]
    sent, end = play(acts, statuses=sts)
    t_e = next(t for t, p, _ in sent if p == "estop")
    t_r = next(t for t, p, _ in sent if p == "release")
    during = [t for t, p, _ in sent if p == "joint_setpoint" and t_e < t < t_r]
    assert during and max(during) - t_e >= 1.0 - 0.02
    after = [pl for t, p, pl in sent if p == "joint_setpoint" and t > t_r]
    assert after and all(a == after[0] for a in after)  # one target, computed once from the measured position
    q = np.array(after[0]["chains"]["main"]["position"])
    assert np.allclose(np.abs(q - HOME), 0.1)


def test_estop_bad_sends_raw_bytes():
    sent, _ = play(build("estop_bad", ARM, HOME, "setpoint", DEFAULTS))
    assert [pl for _, p, pl in sent if p == "estop"] == [MALFORMED_ESTOP]


@pytest.mark.parametrize("mode", ["setpoint", "trajectory"])
def test_limits_command_is_0_1_past_the_nearest_limit(mode):
    sent, _ = play(build("limits", ARM, HOME, mode, DEFAULTS))
    _, port, pl = sent[0]
    if mode == "setpoint":
        q = np.array(pl["chains"]["main"]["position"])
    else:
        q = np.array(pl["points"][-1]["chains"]["main"])
    over = np.maximum(q - ARM.upper, ARM.lower - q)
    assert np.isclose(np.max(over), 0.1) and np.sum(over > 0) == 1
    assert int(np.argmax(over)) == 2  # j3 (0.6 -> 1.2 at 2.5 rad/s) is nearest in time


def test_wait_counts_the_latest_status_and_moves_the_anchor():
    pred = status_pred("estop", ("confirmed",))
    acts = [WaitStatus(pred, 5.0), Send(0.5, "release", {"id": "r"}), End(0.6)]
    sent, end = play(acts, statuses=[(0.0, {"estop": {"reason": "x", "state": "confirmed"}})])
    assert sent[0][0] == pytest.approx(0.5) and end == pytest.approx(0.6)


@pytest.mark.parametrize("mode", ["setpoint", "trajectory"])
def test_commands_stay_inside_the_limits_when_the_arm_reads_past_one(mode):
    # an arm resting on a hard stop, 0.022 rad below j2's lower limit
    q0 = HOME.copy()
    q0[1] = ARM.lower[1] - 0.022
    for name in MODE_SCENARIOS[mode]:
        p, ctx = Player(build(name, ARM, q0, mode, DEFAULTS)), Ctx(q=q0.copy())
        p.start(0.0)
        positions = []
        for k in range(3000):
            for port, pl in p.poll(k * 0.01, ctx):
                if port == "joint_setpoint":
                    positions.append(pl["chains"]["main"]["position"])
                elif port == "joint_trajectory":
                    positions += [pt["chains"]["main"] for pt in pl["points"]]
            if p.done:
                break
        if not positions:  # boot sends nothing
            continue
        q = np.array(positions)
        over = np.maximum(q - ARM.upper, ARM.lower - q)
        if name == "limits":  # the one deliberate out-of-limit joint; every other joint inside
            assert np.sum(np.max(over, axis=0) > 0) == 1, name
        else:
            assert np.all(over <= 0), name


def test_estop_commands_keep_coming_for_1_s_after_confirmed():
    for mode in ("setpoint", "trajectory"):
        acts = build("estop", ARM, HOME, mode, DEFAULTS)
        sent, _ = play(acts, statuses=[(2.5, {"estop": {"reason": "l1_estop", "state": "confirmed"}}),
                                       (4.0, {"release": {"id": "l1_release", "state": "done"}})])
        t_r = next(t for t, p, _ in sent if p == "release")
        latched = [t for t, p, _ in sent if p in ("joint_setpoint", "joint_trajectory") and 2.5 < t < t_r]
        assert latched and latched[-1] - 2.5 >= 1.0 - 0.02, mode


def test_expiry_streams_the_velocity_aware_step():
    """A4.expiry_stop needs the arm still far from the streamed target after the expiry: the step is the velocity
    term alone per joint (test_expiry_step.py covers the no-velocity and clipping cases)."""
    sent, _ = play(build("expiry", ARM, HOME, "setpoint", DEFAULTS))
    sps = [pl for _, port, pl in sent if port == "joint_setpoint"]
    got = np.array(sps[-1]["chains"]["main"]["position"])
    mid = (ARM.lower + ARM.upper) / 2
    step = ARM.velocity * (0.3 + DEFAULTS.setpoint_expiry_s + 0.1) + 0.1 + 0.05
    expected = np.clip(HOME + np.where(HOME <= mid, 1, -1) * step, ARM.lower + 0.01, ARM.upper - 0.01)
    assert np.allclose(got, expected)
    assert np.max(np.abs(got - HOME)) > 0.5  # i.e. not the capped target


# ---------------------------------------------------------------- end effector

def _ee(t, id, state):
    return (t, {"end_effector": {"kind": "gripper", "position": 0.5, "target": None, "id": id, "state": state,
                                 "fault": None}})


@pytest.mark.parametrize("mode", ["setpoint", "trajectory"])
def test_ee_scenarios_build_in_both_modes(mode):
    assert EE_SCENARIOS == ("ee_move", "ee_estop", "ee_bad", "ee_stop")
    answers = [_ee(1.0, "l1_ee_open", "reached"), _ee(2.0, "l1_ee_close", "reached"),
               (1.6, {"estop": {"reason": "l1_estop", "state": "confirmed"}}),
               (1.6, {"stop": {"id": "l1_ee_stop", "state": "confirmed"}})]
    for name in EE_SCENARIOS:
        acts = build(name, ARM, HOME, mode, DEFAULTS)
        assert isinstance(acts[-1], End), name
        assert math.isfinite(script_duration(acts)), name
        assert planned_duration(name, ARM, mode, DEFAULTS) >= script_duration(acts) - 1e-6, name
        sent, end = play(acts, statuses=answers, until=30.0)
        assert end is not None, name
        ports = {p for _, p, _ in sent}
        assert "end_effector" in ports and not ports & {"joint_setpoint", "joint_trajectory"}, name
        if name in ("ee_estop", "ee_stop"):
            t_close = next(t for t, p, pl in sent if p == "end_effector" and pl["id"] == "l1_ee_close")
            t_req = next(t for t, p, _ in sent if p == ("estop" if name == "ee_estop" else "stop"))
            assert t_close == pytest.approx(1.0, abs=0.011) and t_req - t_close == pytest.approx(EE_MID_S, abs=0.011)
    sent, _ = play(build("ee_bad", ARM, HOME, mode, DEFAULTS))
    ee = [pl for _, p, pl in sent if p == "end_effector"]
    assert len(ee) == 5 and sum(isinstance(pl, bytes) for pl in ee) == 2
    assert b"NaN" in ee[1] and ee[3] == b"not json"
    assert ee[0] == {"id": "l1_ee_range", "position": 1.5, "effort": None}
    assert ee[4] == {"id": "l1_ee_effort", "position": 0.0, "effort": 2.0}


def test_ee_waits_use_ee_timeout():
    d = dataclasses.replace(DEFAULTS, ee_timeout_s=8.0)
    for mode in ("setpoint", "trajectory"):
        waits = [a.timeout for a in build("ee_move", ARM, HOME, mode, d) if isinstance(a, WaitStatus)]
        assert waits == [pytest.approx(8.2), pytest.approx(8.2)]
