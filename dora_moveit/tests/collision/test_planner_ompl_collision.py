"""The ``ompl`` planner checks arm-vs-scene and arm-vs-arm collisions with the description's geometry."""

import numpy as np
import pytest

from dora_moveit.motion_planner.planner_ompl_with_collision_op import PlannerOperator
from ..conftest import DUAL_DESCRIPTION, REF_ARM_DESCRIPTION, _use_description

from .test_arm_model_queries import folded_arm

GOAL = [-2.2, -0.4, -0.6, 0.0]
# a box the straight joint-space line from home to GOAL runs into, with both end poses clear of it
BLOCKER = {"name": "blocker", "type": "box", "position": [-0.12, 0.17, 0.69], "dimensions": [0.1, 0.1, 0.1]}
# boxes around one link of GOAL / of home
AT_GOAL = {"name": "at_goal", "type": "box", "position": [0.2, 0.27, 0.58], "dimensions": [0.2, 0.2, 0.2]}
AT_START = {"name": "at_start", "type": "box", "position": [-0.04, -0.01, 0.7], "dimensions": [0.2, 0.2, 0.2]}


@pytest.fixture
def arm_op(monkeypatch):
    _use_description(monkeypatch, REF_ARM_DESCRIPTION)
    monkeypatch.delenv("PLANNER_COLLISION", raising=False)
    np.random.seed(0)
    return PlannerOperator()


def home(op):
    return np.asarray(op.planner.config.NAMED_POSES["home"], dtype=float)


def request(start, goal, **extra):
    return {"start": list(start), "goal": list(goal), "max_time": 10.0, **extra}


def add(op, *objs):
    op.process_scene_update({"world_objects": list(objs), "version": op.last_scene_version + 1})


def test_no_ground_box_by_default(arm_op):
    assert arm_op.planner.collision_checker.environment_objects == []


def test_detour_around_box(arm_op):
    op, start, goal = arm_op, home(arm_op), np.array(GOAL)
    model = op.planner.model
    assert op.planner.is_motion_valid(start, goal)  # without the box the straight line is free
    add(op, BLOCKER)
    objects = op.planner.collision_checker.environment_objects
    # the box keeps the collision margin to home and to GOAL, and the straight line between them hits it
    assert model.env_collisions(start, objects) == [] and model.env_collisions(goal, objects) == []
    assert op.planner.is_state_valid(start) and op.planner.is_state_valid(goal)
    line = [start + t * (goal - start) for t in np.linspace(0.0, 1.0, 101)]
    assert any(model.env_collisions(q, objects, margin=0.0) for q in line)
    assert not op.planner.is_motion_valid(start, goal)
    traj, status = op.process_plan_request(request(start, goal))
    assert status["success"], status["message"]
    assert np.allclose(traj[0], start) and np.allclose(traj[-1], goal)
    for a, b in zip(traj[:-1], traj[1:]):
        assert op.planner.is_motion_valid(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("planner", ["rrt_connect", "rrt"])
def test_path_runs_from_start_to_goal(arm_op, planner):
    op, start, goal = arm_op, home(arm_op), np.array(GOAL)
    add(op, BLOCKER)
    for seed in range(20):
        np.random.seed(seed)
        traj, status = op.process_plan_request(request(start, goal, planner=planner))
        assert status["success"], (seed, status["message"])
        assert np.allclose(traj[0], start) and np.allclose(traj[-1], goal), seed
        assert op.planner.is_motion_valid(start, traj[1]), seed


@pytest.mark.parametrize("planner", ["rrt_star", "prm", "no_such_planner"])
def test_unsupported_planner_refused(arm_op, monkeypatch, planner):
    ran = []
    for name in ("plan_rrt", "plan_rrt_connect"):
        real = getattr(arm_op.planner, name)
        monkeypatch.setattr(arm_op.planner, name, lambda req, real=real, name=name: (ran.append(name), real(req))[1])
    traj, status = arm_op.process_plan_request(request(home(arm_op), GOAL, planner=planner))
    assert ran == []  # no other algorithm runs in its place
    assert not status["success"] and not traj
    assert status["message"] == f"unsupported planner '{planner}' (supported: rrt, rrt_connect)"


def test_goal_in_collision_refused(arm_op):
    add(arm_op, AT_GOAL)
    traj, status = arm_op.process_plan_request(request(home(arm_op), GOAL))
    assert not status["success"] and not traj
    assert status["message"].startswith("goal in collision:") and "at_goal" in status["message"]


def test_start_in_collision_refused(arm_op):
    add(arm_op, AT_START)
    traj, status = arm_op.process_plan_request(request(home(arm_op), GOAL))
    assert not status["success"]
    assert status["message"].startswith("start in collision:") and "at_start" in status["message"]


def band_box(op, start, gap_fraction=0.5):
    """A box above the highest arm sphere at ``start``, its face inside the margin band but not touching."""
    model = op.planner.model
    centers = model.sphere_centers(start)
    top = int(np.argmax(centers[:, 2]))
    gap = model.margin * gap_fraction
    pos = centers[top] + [0.0, 0.0, model.radii[top] + gap + 0.05]
    return {"name": "band_box", "type": "box", "position": [float(v) for v in pos], "dimensions": [0.1, 0.1, 0.1]}


def test_start_inside_margin_band_plans_without_margin(arm_op, capsys):
    op, start, goal = arm_op, home(arm_op), np.array(GOAL)
    box = band_box(op, start)
    add(op, box)
    objects = op.planner.collision_checker.environment_objects
    model = op.planner.model
    assert model.env_collisions(start, objects, margin=0.0) == [] and model.env_collisions(start, objects)
    assert not op.planner.is_state_valid(start)
    traj, status = op.process_plan_request(request(start, goal))
    assert status["success"], status["message"]
    out = capsys.readouterr().out
    assert "start within the collision margin of band_box" in out and "checked without margin for this plan" in out
    assert np.allclose(traj[0], start) and np.allclose(traj[-1], goal)
    for a, b in zip(traj[:-1], traj[1:]):
        for q in np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.05) + 1)):
            assert model.env_collisions(q, objects, margin=0.0) == []
    # the relaxation ended with the plan
    assert op.planner._relaxed_env == frozenset()
    assert not op.planner.is_state_valid(start)


def test_start_overlapping_refused_not_relaxed(arm_op):
    op = arm_op
    add(op, band_box(op, home(op), gap_fraction=-0.5))
    traj, status = op.process_plan_request(request(home(op), GOAL))
    assert not status["success"] and not traj
    assert status["message"].startswith("start in collision:") and "band_box" in status["message"]


def test_start_self_collision_only_plans(arm_op, capsys):
    model, folded, pairs = folded_arm()
    free = home(arm_op)
    assert model.first_collision(free, []) is None
    traj, status = arm_op.process_plan_request(request(folded, free))
    assert status["success"], status["message"]
    assert "start in self-collision" in capsys.readouterr().out
    assert arm_op.planner._ignore_pairs == frozenset()
    other = np.zeros_like(free)
    assert model.first_collision(other, []) is None
    traj, status = arm_op.process_plan_request(request(folded, other))
    assert status["success"], status["message"]
    assert "start in self-collision" in capsys.readouterr().out


def test_scene_broadcast_replaces_obstacles(arm_op):
    op, start, goal = arm_op, home(arm_op), np.array(GOAL)
    op.process_scene_update({"world_objects": [BLOCKER], "version": 1})
    assert not op.planner.is_motion_valid(start, goal)
    _, status = op.process_plan_request(request(start, goal))
    assert status["success"]
    op.process_scene_update({"world_objects": [], "version": 2})
    assert op.planner.is_motion_valid(start, goal)


def test_planner_collision_off(monkeypatch, arm_op, capsys):
    monkeypatch.setenv("PLANNER_COLLISION", "OFF")
    np.random.seed(0)
    op = PlannerOperator()
    add(op, AT_GOAL)
    _, status = op.process_plan_request(request(home(op), GOAL))
    assert status["success"], status["message"]
    assert "collision checking is disabled" in capsys.readouterr().out


def test_planner_collision_invalid_value(monkeypatch, arm_op):
    monkeypatch.setenv("PLANNER_COLLISION", "maybe")
    with pytest.raises(ValueError, match="PLANNER_COLLISION=maybe is not valid; use on or off"):
        PlannerOperator()


def test_plan_time_reference_scene(arm_op):
    op = arm_op
    add(op, BLOCKER)
    _, status = op.process_plan_request(request(home(op), GOAL))
    assert status["success"] and status["planning_time"] < 5.0
    print(f"detour: {status['planning_time']:.3f}s, {op.planner.collision_checks} checks")

    np.random.seed(0)
    free = PlannerOperator()
    poses = free.planner.config.NAMED_POSES
    _, status = free.process_plan_request(request(poses["home"], poses["ready"]))
    assert status["success"] and status["planning_time"] < 5.0
    print(f"home->ready: {status['planning_time']:.3f}s, {free.planner.collision_checks} checks")


def test_dual_mode_plan(monkeypatch):
    _use_description(monkeypatch, DUAL_DESCRIPTION)
    monkeypatch.delenv("PLANNER_COLLISION", raising=False)
    np.random.seed(0)
    op = PlannerOperator()
    per = op.planner.config.NAMED_POSES_PER_CHAIN
    chains = list(op.planner.config.ARM_CHAINS)
    home_q = np.concatenate([per[c]["home"] for c in chains])
    ready_q = np.concatenate([per[c]["ready"] for c in chains])
    assert op.planner.is_state_valid(home_q) and op.planner.is_state_valid(ready_q)
    traj, status = op.process_plan_request(request(home_q, ready_q, mode="dual_arm"))
    assert status["success"], status["message"]
    assert np.allclose(traj[0], home_q) and np.allclose(traj[-1], ready_q)
    for a, b in zip(traj[:-1], traj[1:]):
        assert op.planner.is_motion_valid(np.asarray(a), np.asarray(b))
