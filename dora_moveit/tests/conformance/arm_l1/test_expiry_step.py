"""A4.expiry_stop's step: what the joint's velocity covers before the check, plus the judge's margin; 20 % of the range only where there is no velocity."""

import numpy as np
import pytest

from dora_moveit.controller.messages import DEFAULTS
from dora_moveit.conformance.arm_l1 import checks
from dora_moveit.conformance.arm_l1.scenarios import (EXPIRY_DISCRIMINATING_RAD, EXPIRY_EXTRA_RAD, EXPIRY_MARGIN_S, EXPIRY_STREAM_S,
                              LIMIT_MARGIN, Arm, build, expiry_step)


def arm_of(lower, upper, velocity):
    return Arm({"main": tuple(f"j{i}" for i in range(len(lower)))}, np.array(lower, float),
               np.array(upper, float), np.array(velocity, float))


def test_constants_match_the_judge():
    assert EXPIRY_MARGIN_S == checks.EXPIRY_MARGIN_S
    assert EXPIRY_DISCRIMINATING_RAD == checks.EXPIRY_DISCRIMINATING
    assert EXPIRY_EXTRA_RAD == 0.05


def test_slow_wide_joint_gets_the_velocity_distance_not_20_percent():
    arm = arm_of([-3.0], [3.0], [1.0])  # 20 % = 1.2, the velocity distance is smaller
    want = 1.0 * (EXPIRY_STREAM_S + DEFAULTS.setpoint_expiry_s + EXPIRY_MARGIN_S) + 0.1 + 0.05
    assert want < 1.2
    assert expiry_step(arm, DEFAULTS)[0] == pytest.approx(want)


def test_fast_short_range_joint_gets_the_velocity_distance():
    arm = arm_of([-1.7], [1.7], [3.0])  # 20 % = 0.68
    want = 3.0 * (EXPIRY_STREAM_S + DEFAULTS.setpoint_expiry_s + EXPIRY_MARGIN_S) + 0.1 + 0.05
    assert want > 0.68
    assert expiry_step(arm, DEFAULTS)[0] == pytest.approx(want)


def test_joint_without_velocity_keeps_20_percent():
    arm = arm_of([-1.7, -3.0], [1.7, 3.0], [0.0, np.nan])
    assert np.allclose(expiry_step(arm, DEFAULTS), [0.68, 1.2])


def test_scenario_clips_into_the_limits():
    arm = arm_of([-1.7], [1.7], [30.0])  # step far larger than the range
    q0 = np.array([-1.0])
    acts = build("expiry", arm, q0, "setpoint", DEFAULTS)
    sp = [a for a in acts if getattr(a, "port", None) == "joint_setpoint"][-1].payload
    assert sp["chains"]["main"]["position"][0] == pytest.approx(1.7 - LIMIT_MARGIN)


def test_scenario_moves_the_velocity_step_toward_the_middle():
    arm = arm_of([-1.7, -1.7], [1.7, 1.7], [3.0, 3.0])
    q0 = np.array([-1.0, 1.0])
    step = expiry_step(arm, DEFAULTS)[0]
    acts = build("expiry", arm, q0, "setpoint", DEFAULTS)
    sp = [a for a in acts if getattr(a, "port", None) == "joint_setpoint"][-1].payload
    got = np.array(sp["chains"]["main"]["position"])
    assert np.allclose(got, [-1.0 + step, 1.0 - step])
