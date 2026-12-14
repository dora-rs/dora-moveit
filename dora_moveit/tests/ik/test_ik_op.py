"""IKOperator: dls by default, position-only requests, a status that is strict JSON."""

import json

import numpy as np
import pytest

from dora_moveit.config import load_config
from dora_moveit.ik_solver import DEFAULT_SOLVER_TYPE
from dora_moveit.ik_solver.advanced_ik_solver import DifferentialEvolutionIKSolver, TracIKSolver
from dora_moveit.ik_solver.dls import DLSIKSolver
from dora_moveit.ik_solver.ik_op import IKOperator, NumericalIKSolver, _json_default

from .test_dls import SEEDS, angle

HOME = np.array(SEEDS["home"])


def _fk(op, q):
    return op.solver.fk.compute_fk(np.asarray(q, dtype=float))


def test_default_solver_is_dls(six_joint_description_env):
    assert DEFAULT_SOLVER_TYPE == "dls"
    assert isinstance(IKOperator(num_joints=6).solver, DLSIKSolver)


@pytest.mark.parametrize("solver_type, solver_class", [
    ("dls", DLSIKSolver), ("tracik", TracIKSolver), ("de", DifferentialEvolutionIKSolver),
    ("simple", NumericalIKSolver),
])
def test_each_solver_type_builds_its_solver(six_joint_description_env, solver_type, solver_class):
    assert type(IKOperator(num_joints=6, solver_type=solver_type).solver) is solver_class


@pytest.mark.parametrize("solver_type", ["DLS", "trac_ik", "no_such_solver", ""])
def test_unsupported_solver_type_refused(six_joint_description_env, solver_type):
    # a wrong IK_SOLVER_TYPE stops the IK node at start; it never runs another solver in its place
    with pytest.raises(ValueError) as exc:
        IKOperator(num_joints=6, solver_type=solver_type)
    assert str(exc.value) == f"unsupported IK solver type {solver_type!r} (supported: dls, tracik, de, simple)"


def test_position_only_request_holds_seed_orientation(six_joint_description_env):
    op = IKOperator(num_joints=6)
    op.process_joint_state(HOME)
    p0, R0 = _fk(op, HOME)
    sol, status = op.process_ik_request(np.float32([p0[0], p0[1] + 0.05, p0[2]]))
    assert sol is not None and status["success"] and status["reason"] == ""
    p, R = _fk(op, sol)
    assert np.linalg.norm(p - (p0 + [0, 0.05, 0])) <= 2e-3
    assert angle(R, R0) <= np.radians(0.5)


def test_failed_request_reports_reason(six_joint_description_env):
    op = IKOperator(num_joints=6)
    op.process_joint_state(HOME)
    p0, _ = _fk(op, HOME)
    sol, status = op.process_ik_request(np.float32([p0[0] + 2.0, p0[1], p0[2]]))
    assert sol is None and not status["success"] and status["reason"] == "ik_no_solution"
    assert "orientation_error" in status


def test_invalid_length_is_refused(six_joint_description_env):
    op = IKOperator(num_joints=6)
    sol, status = op.process_ik_request(np.float32([0.1, 0.2]))
    assert sol is None and not status["success"]
    assert "Expected 3, 6, 7 or 13" in status["error"]


def test_status_is_json_serialisable(six_joint_description_env):
    op = IKOperator(num_joints=6)
    op.process_joint_state(HOME)
    p0, _ = _fk(op, HOME)
    _, status = op.process_ik_request(np.float32([p0[0], p0[1] + 0.02, p0[2]]))
    json.dumps(status, default=_json_default, allow_nan=False)
    # a refused request: its errors are infinite, the status says null
    _, status = op.process_ik_request(np.float32([np.nan, 0.0, 0.3, 0.0, 0.0, 0.0]))
    assert status["success"] is False and status["reason"] == "bad_request"
    json.dumps(status, default=_json_default, allow_nan=False)
    assert status["error"] is None and status["orientation_error"] is None
