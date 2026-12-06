"""MoveGroup relative moves: plan_relative_path, shift_pose_target and the compute_cartesian_path shape."""

import numpy as np
import pytest

from dora_moveit.config import load_config
from dora_moveit.ik_solver.dls import DLSIKSolver

from ..conftest import arm_state_event
from ..ik.test_dls import SEEDS
from .conftest import ScriptedNode

HOME = SEEDS["home"]


@pytest.fixture
def group(six_joint_description_env):
    from dora_moveit.workflow.move_group import MoveGroup

    chain, names = next(iter(six_joint_description_env.items()))
    node = ScriptedNode([arm_state_event({chain: dict(zip(names, HOME))})])
    return MoveGroup("arm", node=node), node


def test_shift_pose_target_refuses_long_step(group):
    mg, node = group
    assert mg.shift_pose_target(0.2, 0, 0) is False and mg.last_error == "step_too_long"
    assert "cartesian_trajectory" not in [port for port, _ in node.sent]


def test_shift_pose_target_sends_cartesian_trajectory(group):
    mg, node = group
    assert mg.shift_pose_target(0, 0.05, 0, wait=False) is True
    port, value = node.sent[-1]
    assert port == "cartesian_trajectory" and len(value.to_pylist()) == 6 * 6  # 6 waypoints x 6 joints
    assert mg.last_error == ""


def test_zero_relative_move_is_a_no_op(group):
    mg, _ = group
    path = mg.plan_relative_path(0, 0, 0)
    assert path.fraction == 1.0 and path.trajectory == [HOME]


def test_shift_pose_target_zero_sends_nothing(group):
    mg, node = group
    assert mg.shift_pose_target(0, 0, 0) is True and node.sent == []


@pytest.mark.parametrize("d", [(np.nan, 0, 0), (0, np.inf, 0)])
def test_non_finite_relative_move_is_refused(group, d):
    mg, node = group
    assert mg.shift_pose_target(*d) is False and mg.last_error == "bad_params" and node.sent == []


def test_failed_execution_sets_last_error(group):
    mg, _ = group
    mg.execute = lambda *a, **k: False
    assert mg.shift_pose_target(0, 0.02, 0) is False and mg.last_error == "execution_failed"


def test_compute_cartesian_path_keeps_its_return_shape(group):
    mg, _ = group
    p0, _ = DLSIKSolver(load_config()).fk.compute_fk(np.array(HOME))
    traj, fraction = mg.compute_cartesian_path([list(p0 + (0, 0, -0.02))])
    assert fraction == 1.0 and len(traj) == 3 and mg.last_error == ""


@pytest.mark.parametrize("limit", [np.nan, 0.0, -0.1])
def test_relative_step_limit_that_is_not_a_positive_number_is_refused(group, limit):
    mg, node = group
    assert mg.shift_pose_target(0, 0.05, 0, max_relative_step_m=limit) is False and mg.last_error == "bad_params"
    assert node.sent == []


@pytest.mark.parametrize("move", [(0, 0.05, 0), (0, 0, 0)])
@pytest.mark.parametrize("kwargs", [{"max_joint_step_rad": np.nan}, {"eef_step": np.nan}])
def test_relative_path_with_a_bad_step_is_refused(group, move, kwargs):
    mg, _ = group
    path = mg.plan_relative_path(*move, **kwargs)
    assert path.reason == "bad_params" and path.fraction == 0.0 and path.trajectory == [HOME]
    assert mg.last_error == "bad_params"
