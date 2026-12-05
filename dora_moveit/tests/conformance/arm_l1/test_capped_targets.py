"""The capped "toward the middle" rule shared by L1 and L2: no joint moves more than the cap."""

import numpy as np
import pytest

from dora_moveit.conformance.arm_l1.scenarios import (FAR_CAP_RAD, FAR_FRACTION, LIMIT_MARGIN, OFFSET_CAP_RAD, OFFSET_FRACTION,
                              far_point, toward_middle)

# joint 0: +-2 pi (a 20 % move is 2.5 rad), joint 1: range 1.0 (20 % = 0.2, below the cap), joint 2: +-2 pi near upper
LOWER = np.array([-2 * np.pi, -0.5, -2 * np.pi])
UPPER = np.array([2 * np.pi, 0.5, 2 * np.pi])


def test_constants():
    assert OFFSET_CAP_RAD == 0.5 and FAR_CAP_RAD == 1.0 and OFFSET_FRACTION == 0.2 and FAR_FRACTION == 0.25


def test_wide_joint_moves_exactly_the_cap_toward_the_middle():
    q = np.array([-1.0, 0.0, 3.0])
    t = toward_middle(q, LOWER, UPPER)
    assert t[0] - q[0] == pytest.approx(OFFSET_CAP_RAD)    # below the middle: up
    assert t[2] - q[2] == pytest.approx(-OFFSET_CAP_RAD)   # above the middle: down


def test_joint_below_the_cap_moves_as_before():
    q = np.array([0.0, -0.3, 0.0])
    t = toward_middle(q, LOWER, UPPER)
    assert t[1] - q[1] == pytest.approx(OFFSET_FRACTION * 1.0)
    assert abs(t[1] - q[1]) < OFFSET_CAP_RAD


def test_limits_still_respected():
    q = np.array([-2 * np.pi + 0.001, 0.5 - 0.001, 2 * np.pi])
    t = toward_middle(q, LOWER, UPPER)
    assert np.all(t >= LOWER + LIMIT_MARGIN) and np.all(t <= UPPER - LIMIT_MARGIN)
    # a start past a limit is clipped inside it, never pushed further out
    t = toward_middle(LOWER - 0.2, LOWER, UPPER)
    assert np.all(t >= LOWER + LIMIT_MARGIN)


def test_fraction_argument_is_still_capped():
    t = toward_middle(np.array([0.0, 0.0, 0.0]), LOWER, UPPER, fraction=0.5)
    assert abs(t[0]) == pytest.approx(OFFSET_CAP_RAD)


def test_far_point_is_capped_at_1_rad_in_the_old_direction():
    q = np.array([-1.0, -0.4, 3.0])
    f = far_point(q, LOWER, UPPER)
    assert f[0] - q[0] == pytest.approx(FAR_CAP_RAD)       # was the 75 % point: up
    assert f[2] - q[2] == pytest.approx(-FAR_CAP_RAD)      # was the 25 % point: down
    # narrow joint: the old far point (75 % of 1.0 range from lower = 0.25) is 0.65 away, under the cap
    assert f[1] == pytest.approx(-0.5 + 0.75 * 1.0)
    assert np.all(f >= LOWER + LIMIT_MARGIN) and np.all(f <= UPPER - LIMIT_MARGIN)
