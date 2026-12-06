"""MoveGroup pose targets: 3 values (position only), 6 or 7; every path that solves one sends a matching ik_request."""

import numpy as np
import pytest

from .test_move_group_plan_ids import B_GOAL, _ik_solution_event, _motion_reply

POSITION = [0.3, 0.0, 0.3]


def _ik_requests(node):
    return [np.asarray(value.to_pylist()) for port, value in node.sent if port == "ik_request"]


def _ik_then_motion_reply():
    """Answer an ik_request with a solution, and plan and execute every executing plan_request."""
    motion = _motion_reply()

    def reply(port, value):
        if port == "ik_request":
            return [_ik_solution_event(B_GOAL)]
        return motion(port, value)
    return reply


def test_position_only_target_go(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    node.reply = _ik_then_motion_reply()
    mg.set_pose_target(POSITION)
    assert mg.go(wait=True, timeout=5.0) is True
    (request,) = _ik_requests(node)
    np.testing.assert_allclose(request, POSITION, atol=1e-6)
    (plan,) = node.sent_on("plan_request")
    np.testing.assert_allclose(plan["goal"], B_GOAL, atol=1e-6)


def test_position_only_target_begin_motion_async(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.set_pose_target(POSITION)
    mg.begin_motion_async()
    (request,) = _ik_requests(node)
    np.testing.assert_allclose(request, POSITION, atol=1e-6)
    assert mg._pending_pose_plan is True and node.sent_on("plan_request") == []


def test_compute_ik_position_only(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    node.reply = _ik_then_motion_reply()
    solution = mg.compute_ik(POSITION)
    np.testing.assert_allclose(solution, B_GOAL, atol=1e-6)
    (request,) = _ik_requests(node)
    np.testing.assert_allclose(request, POSITION, atol=1e-6)


def test_compute_ik_position_only_with_seed_is_refused(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    with pytest.raises(ValueError, match="a seed needs a 6- or 7-value pose"):
        mg.compute_ik(POSITION, seed=[0.0] * 4)
    assert node.sent == []


@pytest.mark.parametrize("pose", [[0.3, 0.0], [0.3, 0.0, 0.3, 0.0], [0.0] * 8])
def test_pose_target_of_another_length_is_refused(mg_fake_node, pose):
    with pytest.raises(ValueError, match="3, 6 or 7"):
        mg_fake_node.mg.set_pose_target(pose)


@pytest.mark.parametrize("pose", [[0.3, 0.0, 0.3, 0.0, 0.0, 0.0], [0.3, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0]])
def test_six_and_seven_value_targets_still_send_them(mg_fake_node, pose):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.set_pose_target(pose)
    mg.begin_motion_async()
    (request,) = _ik_requests(node)
    np.testing.assert_allclose(request, pose, atol=1e-6)
