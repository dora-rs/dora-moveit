"""cartesian_path: straight steps on the DLS solver, orientation held, joint jumps refused."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dora_moveit.config import load_config
from dora_moveit.ik_solver.dls import DLSIKSolver
from dora_moveit.workflow.cartesian import cartesian_path

from ..ik.test_dls import MOVES, SEEDS, angle

HOME = SEEDS["home"]


def _setup():
    solver = DLSIKSolver(load_config())
    p0, R0 = solver.fk.compute_fk(np.array(HOME))
    return solver, p0, R0


def _max_step(trajectory):
    return float(np.max(np.abs(np.diff(np.array(trajectory), axis=0))))


@pytest.mark.parametrize("move", MOVES)
def test_relative_path_holds_orientation_and_stays_near(six_joint_description_env, move):
    solver, p0, R0 = _setup()
    path = cartesian_path(solver.fk, solver, HOME, [list(p0 + move)])
    assert path.fraction == 1.0 and path.reason == "" and len(path.trajectory) == 6  # start + 5 steps of 1 cm
    assert all(angle(solver.fk.compute_fk(np.array(q))[1], R0) <= np.radians(0.5) for q in path.trajectory)
    assert _max_step(path.trajectory) <= 0.2 and path.max_joint_change <= 0.4
    assert np.linalg.norm(solver.fk.compute_fk(np.array(path.trajectory[-1]))[0] - (p0 + move)) <= 1e-3


def test_waypoint_formats_agree(six_joint_description_env):
    solver, p0, R0 = _setup()
    target = list(p0 + (0, 0.03, 0))
    qx, qy, qz, qw = Rotation.from_matrix(R0).as_quat()
    rpy = Rotation.from_matrix(R0).as_euler("xyz")
    plain = cartesian_path(solver.fk, solver, HOME, [target])
    with_rpy = cartesian_path(solver.fk, solver, HOME, [target + list(rpy)])
    with_quat = cartesian_path(solver.fk, solver, HOME, [target + [qw, qx, qy, qz]])
    assert plain.fraction == with_rpy.fraction == with_quat.fraction == 1.0
    np.testing.assert_allclose(with_rpy.trajectory, plain.trajectory, atol=1e-6)
    np.testing.assert_allclose(with_quat.trajectory, plain.trajectory, atol=1e-6)


def test_joint_jump_ends_path(six_joint_description_env):
    solver, p0, _ = _setup()
    path = cartesian_path(solver.fk, solver, HOME, [list(p0 + (0, 0.05, 0))], max_joint_step_rad=0.001)
    assert path.fraction == 0.0 and path.reason == "joint_jump" and path.trajectory == [HOME]


def test_unreachable_second_waypoint_gives_half(six_joint_description_env):
    solver, p0, _ = _setup()
    path = cartesian_path(solver.fk, solver, HOME, [list(p0 + (0, 0, -0.02)), [2.0, 0.0, 0.0]])
    assert path.fraction == 0.5 and path.reason in ("ik_no_solution", "ik_limits", "joint_jump")


@pytest.mark.parametrize("bad", [[0.3, 0.1], [0.3, np.nan, 0.5]])
def test_bad_waypoint_is_refused(six_joint_description_env, bad):
    solver, _, _ = _setup()
    path = cartesian_path(solver.fk, solver, HOME, [bad])
    assert path.reason == "bad_params" and path.fraction == 0.0 and path.trajectory == [HOME]


@pytest.mark.parametrize("step", [np.nan, 0.0, -0.1])
def test_joint_step_that_is_not_a_positive_number_is_refused(six_joint_description_env, step):
    solver, p0, _ = _setup()
    path = cartesian_path(solver.fk, solver, HOME, [list(p0 + (0, 0.05, 0))], max_joint_step_rad=step)
    assert path.reason == "bad_params" and path.fraction == 0.0 and path.trajectory == [HOME]


def test_infinite_joint_step_turns_the_guard_off(six_joint_description_env):
    solver, p0, _ = _setup()
    path = cartesian_path(solver.fk, solver, HOME, [list(p0 + (0, 0.05, 0))], max_joint_step_rad=np.inf)
    assert path.reason == "" and path.fraction == 1.0


def test_good_then_bad_waypoint_plans_nothing(six_joint_description_env):
    solver, p0, _ = _setup()
    path = cartesian_path(solver.fk, solver, HOME, [list(p0 + (0, 0, -0.02)), [0.3, np.nan, 0.5]])
    assert path.reason == "bad_params" and path.fraction == 0.0 and path.trajectory == [HOME]
