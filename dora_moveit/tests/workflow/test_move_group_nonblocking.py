"""MoveGroup without blocking: plan-only motions, result reads, release without waiting, and late IK answers that
belong to a motion given up (stopped, abandoned, or a timed-out compute_ik) never move the next one."""

import pytest

from dora_moveit.workflow.move_group import IK_ANSWER_TIMEOUT_S

from .conftest import gate_status_event
from .test_move_group_plan_ids import B_GOAL, POSE, READY, _done, _ik_solution_event, _json_event, _trajectory_event


def _ik_status(success, reason=""):
    status = {"success": success, "message": "" if success else "no solution"}
    if reason:
        status["reason"] = reason
    return _json_event("ik_status", status)


def test_plan_only_async_joint_goal(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    before = mg._exec_request_id
    mg.begin_motion_async(READY, execute=False)
    (req,) = node.sent_on("plan_request")
    assert req["execute"] is False and mg.plan_result() is None
    mg.handle_event(_json_event("plan_status", {"plan_id": 1, "success": True, "message": "",
                                                "request_id": req["request_id"], "execute": False}))
    mg.handle_event(_trajectory_event([[0.0] * 4, READY], req["request_id"], False))
    ok, traj, reason = mg.plan_result()
    assert ok and reason == "" and traj[-1] == pytest.approx(READY)
    assert mg._exec_request_id == before and node.sent_on("cartesian_trajectory") == []


def test_plan_only_async_pose_goal_plans_without_executing(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.set_pose_target(POSE[:3])
    mg.begin_motion_async(execute=False)
    assert node.sent[-1][0] == "ik_request" and mg.plan_result() is None
    mg.handle_event(_ik_status(True))
    mg.handle_event(_ik_solution_event(B_GOAL))
    (req,) = node.sent_on("plan_request")
    assert req["execute"] is False and req["goal"] == pytest.approx(B_GOAL, abs=1e-6)


@pytest.mark.parametrize("status, reason", [({"success": False, "reason": "ik_limits", "message": "m"}, "ik_limits"),
                                            ({"success": False, "message": "m"}, "ik_no_solution")])
def test_ik_failure_reason_in_plan_result(mg_fake_node, status, reason):
    mg = mg_fake_node.mg
    mg.set_pose_target(POSE[:3])
    mg.begin_motion_async(execute=False)
    mg.handle_event(_json_event("ik_status", status))
    assert mg.plan_result() == (False, [], reason)


def test_planner_failure_reason(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.begin_motion_async(READY, execute=False)
    rid = node.sent_on("plan_request")[0]["request_id"]
    mg.handle_event(_json_event("plan_status", {"plan_id": 1, "success": False, "message": "no path",
                                                "request_id": rid, "execute": False}))
    assert mg.plan_result() == (False, [], "plan_failed")


def test_stop_drops_a_plan_only_request_in_the_planner(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.begin_motion_async(READY, execute=False)
    rid = node.sent_on("plan_request")[0]["request_id"]
    assert mg.stop(wait=False) is True
    assert mg.plan_result() == (False, [], "stopped")
    mg.handle_event(_trajectory_event([[0.0] * 4, READY], rid, False))  # the late plan
    assert mg.plan_result() == (False, [], "stopped")


def test_plan_only_motion_leaves_the_execution_alone(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.execute([[0.0] * 4, READY], wait=False)
    rid = node.sent_metadata[-1]["request_id"]
    mg.set_pose_target(POSE[:3])
    mg.begin_motion_async(execute=False)  # IK pending; the execution before it still runs
    assert mg.execution_result() is None
    mg.handle_event(_done(rid))
    assert mg.execution_result() is True
    mg.stop(wait=False)
    assert mg.plan_result() == (False, [], "stopped") and mg.execution_result() is True


def test_late_ik_answer_of_a_stopped_pose_motion_is_not_taken_by_the_next(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.set_pose_target(POSE[:3])
    mg.begin_motion_async(execute=False)  # A: IK pending
    mg.stop(wait=False)
    mg.set_pose_target([0.2, 0.1, 0.3])
    mg.begin_motion_async(execute=False)  # B: IK pending
    mg.handle_event(_ik_status(True))
    mg.handle_event(_ik_solution_event(READY))  # A's late answer
    assert node.sent_on("plan_request") == [] and mg.plan_result() is None
    mg.handle_event(_ik_status(True))
    mg.handle_event(_ik_solution_event(B_GOAL))  # B's answer
    assert node.sent_on("plan_request")[-1]["goal"] == pytest.approx(B_GOAL, abs=1e-6)


def test_abandoned_pose_motion_answer_is_skipped(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.set_pose_target(POSE[:3])
    mg.begin_motion_async(execute=False)  # A: IK pending
    mg.begin_motion_async(READY)  # a joint motion abandons A
    assert len(node.sent_on("plan_request")) == 1
    mg.set_pose_target([0.2, 0.1, 0.3])
    mg.begin_motion_async(execute=False)  # C: IK pending
    mg.handle_event(_ik_status(True))
    mg.handle_event(_ik_solution_event(READY))  # A's late answer
    assert len(node.sent_on("plan_request")) == 1 and mg.plan_result() is None
    mg.handle_event(_ik_status(True))
    mg.handle_event(_ik_solution_event(B_GOAL))  # C's answer
    plans = node.sent_on("plan_request")
    assert len(plans) == 2 and plans[-1]["goal"] == pytest.approx(B_GOAL, abs=1e-6)


def test_stop_between_ik_status_and_solution(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.set_pose_target(POSE[:3])
    mg.begin_motion_async(execute=False)  # A: IK pending
    mg.handle_event(_ik_status(True))  # A's status
    mg.stop(wait=False)
    mg.set_pose_target([0.2, 0.1, 0.3])
    mg.begin_motion_async(execute=False)  # B: IK pending
    mg.handle_event(_ik_solution_event(READY))  # A's solution
    assert node.sent_on("plan_request") == []
    mg.handle_event(_ik_status(True))
    mg.handle_event(_ik_solution_event(B_GOAL))  # B's answer
    assert node.sent_on("plan_request")[-1]["goal"] == pytest.approx(B_GOAL, abs=1e-6)


def test_a_lost_ik_answer_expires(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    t = [100.0]
    mg._clock = lambda: t[0]
    mg.set_pose_target(POSE[:3])
    mg.begin_motion_async(execute=False)  # A: the IK node never answers
    mg.stop(wait=False)
    t[0] += IK_ANSWER_TIMEOUT_S + 1.0
    mg.set_pose_target([0.2, 0.1, 0.3])
    mg.begin_motion_async(execute=False)  # B
    mg.handle_event(_ik_status(True))
    mg.handle_event(_ik_solution_event(B_GOAL))  # B's own answer
    assert node.sent_on("plan_request")[-1]["goal"] == pytest.approx(B_GOAL, abs=1e-6)


def test_a_timed_out_compute_ik_answer_is_ignored(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    assert mg.compute_ik(POSE[:3], timeout=0.05) is None  # the IK node answers too late
    # its late answer arrives while the next compute_ik waits, just before that one's own answer
    node.reply = lambda port, value: ([_ik_status(True), _ik_solution_event(READY), _ik_status(True),
                                       _ik_solution_event(B_GOAL)] if port == "ik_request" else [])
    assert mg.compute_ik(POSE[:3]) == pytest.approx(B_GOAL, abs=1e-6)


def test_execution_result(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    assert mg.execution_result() is None
    mg.execute([[0.0] * 4, READY], wait=False)
    rid = node.sent_metadata[-1]["request_id"]
    assert mg.execution_result() is None
    mg.handle_event(_done(rid))
    assert mg.execution_result() is True


def test_release_without_waiting(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    node.events.append(gate_status_event())  # must stay queued: wait=False never polls
    assert mg.release(wait=False) is True
    assert len(node.sent_on("release_request")) == 1 and len(node.events) == 1


def test_gate_status_read(mg_fake_node):
    mg = mg_fake_node.mg
    assert mg.gate_status() is None
    mg.handle_event(gate_status_event())
    status = mg.gate_status()
    assert isinstance(status, dict) and status["latched"] is False
