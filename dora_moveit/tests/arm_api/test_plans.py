import numpy as np
import pytest

from dora_moveit.arm_api.plans import Box, chain_limits, parse_workspace, path_inside, plan_summary
from dora_moveit.description.arm import load_arm_description
from dora_moveit.trajectory_execution.timing import time_parameterize
from tests.conftest import REF_ARM_DESCRIPTION


def test_parse_workspace():
    assert parse_workspace("") is None and parse_workspace("  ") is None
    assert parse_workspace("0,-0.5,0.02,0.6,0.5,0.7") == Box((0, -0.5, 0.02), (0.6, 0.5, 0.7))
    for bad in ("1,2,3", "0,0,0,0,1,1", "a,0,0,1,1,1", "0,0,0,1,1,inf", "0,0,0,1,1,nan"):
        with pytest.raises(ValueError, match="ARM_COMMAND_WORKSPACE"):
            parse_workspace(bad)


def test_box_contains_and_as_dict():
    box = Box((0, -1, 0), (1, 1, 1))
    assert box.contains([0.5, 0, 0.5]) and box.contains([0, -1, 1]) and not box.contains([1.1, 0, 0.5])
    assert box.as_dict() == {"min": [0, -1, 0], "max": [1, 1, 1]}


def test_path_inside_checks_between_points():
    fk = lambda q: (np.array([q[0], 4 * q[0] * (1 - q[0]), 0.0]), np.eye(3))
    box = Box((-1, -1, -1), (2, 0.5, 1))
    assert path_inside(fk, [[0.0], [0.1]], box)
    assert not path_inside(fk, [[0.0], [1.0]], box)
    assert path_inside(fk, [np.array([0.0])], box)


def test_plan_summary():
    chain = load_arm_description(REF_ARM_DESCRIPTION).chains[0]
    v, a = chain_limits(chain)
    n = len(chain.joints)
    traj = [np.zeros(n), np.full(n, 0.2), np.full(n, -0.3)]
    s = plan_summary(traj, v, a)
    assert s["points"] == 3 and s["max_joint_change_rad"] == pytest.approx(0.3)
    assert s["final_joints"] == [-0.3] * n
    assert s["duration_s"] == round(time_parameterize(np.array(traj), v, a).duration, 3) > 0


def test_path_inside_catches_a_detour_between_equal_ends():
    # both ends at the same tool point; the middle swings out of the box
    fk = lambda q: (np.array([0.0, np.sin(np.pi * q[0]), 0.0]), np.eye(3))
    box = Box((-1, -1, -1), (1, 0.5, 1))
    assert not path_inside(fk, [[0.0], [1.0]], box)
    assert path_inside(fk, [[0.0], [0.1]], box)


def test_plan_summary_needs_a_point():
    with pytest.raises(ValueError, match="at least one point"):
        plan_summary([], np.ones(1), np.ones(1))
