"""DLSIKSolver: Cartesian moves that hold the tool orientation, stay near the seed and inside the joint limits."""

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from dora_moveit.config import load_config
from dora_moveit.ik_solver.advanced_ik_solver import ForwardKinematics, IKRequest
from dora_moveit.ik_solver.dls import DLSIKSolver, target_rotation

from ..conftest import SIX_JOINT_DESCRIPTION, _use_description

SEEDS = {"home": [0.4, 0.2, 1.5, 0.4, -0.8, 1.5], "ready": [0.3, -0.1, -1.5, 0.1, -0.9, -1.7]}
MOVES = [(0.05, 0, 0), (-0.05, 0, 0), (0, 0.05, 0), (0, -0.05, 0), (0, 0, 0.05), (0, 0, -0.05)]
REF_READY = [0.0, 0.5, -0.5, 1.0]  # ref_arm's `ready`
REF_MOVES = [(-0.02, 0, 0), (0, 0.02, 0), (0, -0.02, 0), (0, 0, -0.02)]
UNREACHABLE = [(2.0, 0, 0), (-2.0, 0, 0), (0, 2.0, 0), (0, -2.0, 0), (0, 0, 2.0), (0, 0, -2.0)]  # 2 m from the base


def angle(Ra, Rb):
    """The angle (rad) between two rotations: the magnitude of Ra @ Rb.T."""
    return Rotation.from_matrix(Ra @ Rb.T).magnitude()


def _solve_move(seed, move):
    solver = DLSIKSolver(load_config())
    q0 = np.array(seed, dtype=float)
    p0, R0 = solver.fk.compute_fk(q0)
    target = p0 + np.array(move, dtype=float)
    r = solver.solve(IKRequest(target_position=target, seed_joints=q0))
    p, R = solver.fk.compute_fk(r.joint_positions)
    return r, q0, target, R0, p, R


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("move", MOVES)
def test_six_joint_move_holds_orientation(six_joint_description_env, seed, move):
    config = load_config()
    r, q0, target, R_seed, p, R = _solve_move(SEEDS[seed], move)
    assert r.success and r.reason == ""
    assert np.linalg.norm(p - target) <= 1e-3
    assert np.isclose(r.error, np.linalg.norm(p - target))
    assert angle(R, R_seed) <= np.radians(0.5) and r.orientation_error <= np.radians(0.5)
    assert np.max(np.abs(r.joint_positions - q0)) <= 0.4
    assert np.all(config.JOINT_LOWER_LIMITS <= r.joint_positions)
    assert np.all(r.joint_positions <= config.JOINT_UPPER_LIMITS)


def test_six_joint_quaternion_target_is_matched(six_joint_description_env):
    solver = DLSIKSolver(load_config())
    q0 = np.array(SEEDS["home"])
    p0, R_seed = solver.fk.compute_fk(q0)
    R_goal = Rotation.from_euler("z", 10, degrees=True).as_matrix() @ R_seed
    qx, qy, qz, qw = Rotation.from_matrix(R_goal).as_quat()
    r = solver.solve(IKRequest(target_position=p0, target_orientation=np.array([qw, qx, qy, qz]),
                               seed_joints=q0, orientation_type="quaternion"))
    p, R = solver.fk.compute_fk(r.joint_positions)
    assert r.success and r.reason == ""
    assert np.linalg.norm(p - p0) <= 1e-3
    assert angle(R, R_goal) <= np.radians(0.5)
    assert np.isclose(r.orientation_error, angle(R_goal, R), atol=1e-9)


def test_rpy_target_uses_the_link_rpy_convention():
    roll, pitch, yaw = 0.1, -0.2, 0.3
    request = IKRequest(target_position=np.zeros(3), target_orientation=np.array([roll, pitch, yaw]),
                        orientation_type="rpy")
    expected = ForwardKinematics._rot_z(yaw) @ ForwardKinematics._rot_y(pitch) @ ForwardKinematics._rot_x(roll)
    np.testing.assert_allclose(target_rotation(request, np.eye(3)), expected, atol=1e-9)


def test_no_target_orientation_keeps_the_seed_rotation():
    seed_rotation = Rotation.from_euler("xyz", [0.3, 0.2, -0.1]).as_matrix()
    request = IKRequest(target_position=np.zeros(3))
    np.testing.assert_allclose(target_rotation(request, seed_rotation), seed_rotation)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("target", UNREACHABLE)
def test_unreachable_target_fails(six_joint_description_env, seed, target):
    # out of reach whatever the limits: ik_no_solution, even when the attempt ends with a joint on a limit
    solver = DLSIKSolver(load_config())
    r = solver.solve(IKRequest(target_position=np.array(target), seed_joints=np.array(SEEDS[seed])))
    assert not r.success and r.reason == "ik_no_solution"
    assert r.error > 0.5


def test_failed_solve_returns_joints_inside_the_limits(six_joint_description_env):
    config = load_config()
    lower, upper = config.JOINT_LOWER_LIMITS, config.JOINT_UPPER_LIMITS
    r = DLSIKSolver(config).solve(IKRequest(target_position=np.array([0.0, 0.0, -2.0]),
                                            seed_joints=np.array(SEEDS["ready"])))
    q = r.joint_positions
    assert not r.success
    assert np.any(np.isclose(q, lower, rtol=0, atol=1e-9) | np.isclose(q, upper, rtol=0, atol=1e-9))  # pushed there
    assert np.all(lower <= q) and np.all(q <= upper)


def test_limits_reason(six_joint_description_env, tmp_path, monkeypatch):
    raw = yaml.safe_load(SIX_JOINT_DESCRIPTION.read_text())
    chain = raw["chains"]["main"]
    chain["joints"][0].update(lower=-0.05, upper=0.05)
    for pose in chain["named_poses"].values():
        pose[0] = 0.0
    narrow = tmp_path / "six_joint_narrow_j1.arm.yaml"
    narrow.write_text(yaml.safe_dump(raw))
    _use_description(monkeypatch, narrow)

    config = load_config()
    solver = DLSIKSolver(config)
    q0 = np.array(SEEDS["home"])
    q0[0] = 0.0
    p0, _ = solver.fk.compute_fk(q0)
    r = solver.solve(IKRequest(target_position=p0 + np.array([0.0, 0.10, 0.0]), seed_joints=q0))
    assert not r.success and r.reason == "ik_limits"
    assert np.all(config.JOINT_LOWER_LIMITS <= r.joint_positions)
    assert np.all(r.joint_positions <= config.JOINT_UPPER_LIMITS)


def test_seed_past_limit_is_clamped(six_joint_description_env):
    solver = DLSIKSolver(load_config())
    clamped_seed = np.array(SEEDS["home"])
    clamped_seed[1] = 2.0  # j2's upper limit
    seed = clamped_seed.copy()
    seed[1] = 2.0 + 0.03
    target, _ = solver.fk.compute_fk(clamped_seed)
    r = solver.solve(IKRequest(target_position=target, seed_joints=seed))
    assert r.success and r.reason == ""
    assert r.joint_positions[1] <= 2.0
    assert np.max(np.abs(r.joint_positions - clamped_seed)) <= 1e-3


def test_small_move_from_a_seed_past_limit_succeeds(six_joint_description_env):
    solver = DLSIKSolver(load_config())
    clamped_seed = np.array(SEEDS["home"])
    clamped_seed[1] = 2.0  # j2's upper limit
    seed = clamped_seed.copy()
    seed[1] = 2.0 + 0.03
    target = solver.fk.compute_fk(clamped_seed)[0] + np.array([0.01, 0.0, 0.0])
    r = solver.solve(IKRequest(target_position=target, seed_joints=seed))
    p, _ = solver.fk.compute_fk(r.joint_positions)
    assert r.success and r.reason == ""
    assert r.joint_positions[1] <= 2.0
    assert np.linalg.norm(p - target) <= 1e-3


def _bad_request(bad):
    """A request with one bad part: target, seed or orientation (non-finite, wrong length or a zero quaternion)."""
    target = np.array([0.3, 0.1, 0.4])
    seed = np.array(SEEDS["home"])
    orientation, orientation_type = None, "quaternion"
    if bad == "target_nan":
        target[1] = np.nan
    elif bad == "target_inf":
        target[2] = np.inf
    elif bad == "seed_nan":
        seed[3] = np.nan
    elif bad == "orientation_nan":
        orientation = np.array([1.0, 0.0, np.nan, 0.0])
    elif bad == "target_short":
        target = target[:2]
    elif bad == "seed_short":
        seed = seed[:5]
    elif bad == "quaternion_short":
        orientation = np.array([1.0, 0.0, 0.0])
    elif bad == "quaternion_zero":
        orientation = np.zeros(4)
    elif bad == "rpy_short":
        orientation, orientation_type = np.array([0.1, 0.2]), "rpy"
    return IKRequest(target_position=target, target_orientation=orientation, seed_joints=seed,
                     orientation_type=orientation_type)


@pytest.mark.parametrize("bad", ["target_nan", "target_inf", "seed_nan", "orientation_nan"])
def test_non_finite_request_is_refused(six_joint_description_env, bad):
    r = DLSIKSolver(load_config()).solve(_bad_request(bad))
    assert not r.success and r.reason == "bad_request" and r.iterations == 0


@pytest.mark.parametrize("bad", ["target_short", "seed_short", "quaternion_short", "quaternion_zero", "rpy_short"])
def test_malformed_request_is_refused(six_joint_description_env, bad):
    r = DLSIKSolver(load_config()).solve(_bad_request(bad))
    assert not r.success and r.reason == "bad_request" and r.iterations == 0


@pytest.mark.parametrize("move", REF_MOVES)
def test_four_joint_arm_meets_position_reports_orientation(ref_arm_description_env, move):
    r, q0, target, _, p, _ = _solve_move(REF_READY, move)
    assert r.success and r.reason == ""
    assert np.linalg.norm(p - target) <= 1e-3
    assert np.max(np.abs(r.joint_positions - REF_READY)) <= 0.4
    assert np.isfinite(r.orientation_error) and r.orientation_error >= 0.0
    assert not DLSIKSolver(load_config()).full_orientation


def test_six_joint_solver_defaults(six_joint_description_env):
    solver = DLSIKSolver()
    assert solver.full_orientation
    assert solver.position_tolerance == 1e-3 and solver.orientation_tolerance == np.radians(0.5)
