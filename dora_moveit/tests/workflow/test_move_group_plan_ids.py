"""MoveGroup plan request ids: ids on plans and Cartesian trajectories, plan() plans only, a stop or estop cancels
plans still in the planner, late answers to an earlier request are ignored."""

import json
import time

import numpy as np
import pyarrow as pa

from ..conftest import arm_state_event, zero_state
from .conftest import ScriptedNode

READY = [0.0, 0.5, -0.5, 1.0]  # ref arm "ready"


def _json_event(port, obj):
    return {"type": "INPUT", "id": port, "value": pa.array(list(json.dumps(obj).encode("utf-8")), type=pa.uint8())}


def _trajectory_event(waypoints, request_id=None, execute=True):
    flat = np.asarray(waypoints, dtype=np.float32).ravel()
    metadata = {"num_waypoints": len(waypoints), "num_joints": len(waypoints[0]), "execute": execute}
    if request_id is not None:
        metadata["request_id"] = request_id
    return {"type": "INPUT", "id": "trajectory", "value": pa.array(flat, type=pa.float32()), "metadata": metadata}


def _planner_reply(waypoints):
    """Answer a plan_request as a planner does: plan_status and trajectory carry the request's ids."""
    def reply(port, value):
        if port != "plan_request":
            return []
        req = json.loads(bytes(value.to_pylist()).decode("utf-8"))
        ids = {"request_id": req.get("request_id"), "execute": req.get("execute", True)}
        return [_json_event("plan_status", {"plan_id": 1, "success": True, "message": "", **ids}),
                _trajectory_event(waypoints, ids["request_id"], ids["execute"])]
    return reply


def _new_group(spec):
    from dora_moveit.workflow.move_group import MoveGroup

    node = ScriptedNode([arm_state_event(zero_state(spec))])
    return MoveGroup("arm", node=node), node


def test_plan_requests_carry_increasing_ids(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    assert mg.go(READY, wait=False) is True
    assert mg.go(READY, wait=False) is True
    first, second = node.sent_on("plan_request")
    assert first["execute"] is True and second["execute"] is True
    assert isinstance(first["request_id"], int) and second["request_id"] > first["request_id"]
    assert mg._pending_request_id == mg._last_request_id == second["request_id"]
    assert mg._expected_exec_count == 2


def test_plan_is_plan_only(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    waypoints = [[0.0] * 4, READY]
    node.reply = _planner_reply(waypoints)
    before = mg._expected_exec_count
    ok, traj = mg.plan(READY, timeout=2.0)
    (req,) = node.sent_on("plan_request")
    assert req["execute"] is False and req["request_id"] == mg._pending_request_id
    assert mg._expected_exec_count == before
    assert ok is True and np.allclose(traj, waypoints)
    assert [p for p, _ in node.sent] == ["plan_request"]  # nothing went to the executor


def test_execute_after_plan_sends_cartesian_trajectory(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    node.reply = _planner_reply([[0.0] * 4, READY])
    ok, traj = mg.plan(READY, timeout=2.0)
    assert ok
    plan_id = node.sent_on("plan_request")[0]["request_id"]
    before = mg._expected_exec_count
    assert mg.execute(traj, wait=False) is True
    port, value = node.sent[-1]
    meta = node.sent_metadata[-1]
    assert port == "cartesian_trajectory" and len(value.to_pylist()) == 2 * 4
    assert meta["num_waypoints"] == 2 and meta["num_joints"] == 4
    assert meta["request_id"] > plan_id and mg._last_request_id == meta["request_id"]
    assert mg._expected_exec_count == before + 1


def test_stop_carries_cancel_through(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.go(READY, wait=False)
    rid = node.sent_on("plan_request")[-1]["request_id"]
    assert mg.stop(wait=False) is True
    (stop,) = node.sent_on("stop_request")
    assert set(stop) == {"id", "cancel_through"} and stop["cancel_through"] == rid


def test_estop_carries_cancel_through(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.go(READY, wait=False)
    rid = node.sent_on("plan_request")[-1]["request_id"]
    mg.estop("operator")
    assert node.sent_on("estop_request") == [{"reason": "operator", "cancel_through": rid}]


def test_stop_without_plans_has_no_cancel_through(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    assert mg.stop(wait=False) is True
    mg.estop()
    (stop,) = node.sent_on("stop_request")
    assert set(stop) == {"id"}
    assert node.sent_on("estop_request") == [{"reason": "move_group"}]


def test_late_trajectory_of_earlier_request_is_ignored(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.go(READY, wait=False)
    mg.go([0.1, 0.4, -0.4, 0.9], wait=False)
    a, b = (r["request_id"] for r in node.sent_on("plan_request"))
    mg.handle_event(_json_event("plan_status", {"success": False, "message": "late", "request_id": a,
                                                "execute": True}))
    mg.handle_event(_trajectory_event([[0.0] * 4, READY], request_id=a))
    assert mg._plan_done is False and mg._plan_trajectory is None
    mg.handle_event(_trajectory_event([[0.0] * 4, READY], request_id=b))
    assert mg._plan_done is True and mg._plan_success is True


def test_late_trajectory_while_pose_ik_is_pending_is_ignored(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.go(READY, wait=False)
    a = node.sent_on("plan_request")[-1]["request_id"]
    mg.set_pose_target([0.3, 0.0, 0.3, 0.0, 0.0, 0.0])
    mg.begin_motion_async()  # IK first: no plan of this motion is out yet
    mg.handle_event(_trajectory_event([[0.0] * 4, READY], request_id=a))
    assert mg._plan_done is False and mg._plan_trajectory is None


def test_request_ids_increase_across_instances(ref_arm_description_env):
    first, first_node = _new_group(ref_arm_description_env)
    first.go(READY, wait=False)
    first.go(READY, wait=False)
    second, second_node = _new_group(ref_arm_description_env)
    second.go(READY, wait=False)
    assert second_node.sent_on("plan_request")[0]["request_id"] > first_node.sent_on("plan_request")[-1]["request_id"]


def test_request_ids_start_from_the_clock(ref_arm_description_env, monkeypatch):
    from dora_moveit.workflow import move_group as mod

    mg, node = _new_group(ref_arm_description_env)
    patched_ns = time.time_ns() + 10 ** 15  # a later process start: the clock is ahead of every id so far
    monkeypatch.setattr(mod.time, "time_ns", lambda: patched_ns)
    mg.go(READY, wait=False)
    first = node.sent_on("plan_request")[0]["request_id"]
    assert first >= patched_ns // 1000
    mg.go(READY, wait=False)
    assert node.sent_on("plan_request")[1]["request_id"] == first + 1  # the clock stands still: still increasing


# ------------------------------------------------------------ the wait for an execution follows its request id

B_GOAL = [0.1, 0.4, -0.4, 0.9]


def _status_event(**status):
    return _json_event("execution_status", status)


def _done(request_id, execution_count=1, success=True):
    """A finished execution_status as the executor sends it; ``execution_count`` counts only what it began."""
    return _status_event(execution_count=execution_count, is_executing=False, request_id=request_id,
                         state="succeeded" if success else "failed", success=success)


def _motion_reply(execution_count=1):
    """Plan and execute every executing plan_request: plan_status, trajectory, then its finished execution_status."""
    plan = _planner_reply([[0.0] * 4, B_GOAL])

    def reply(port, value):
        events = plan(port, value)
        if port == "plan_request":
            req = json.loads(bytes(value.to_pylist()).decode("utf-8"))
            events.append(_done(req["request_id"], execution_count))
        return events
    return reply


def test_go_after_a_stopped_go_finishes(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.go(READY, wait=False)  # A: still in the planner when the stop goes out, so the executor never begins it
    mg.stop(wait=False)
    node.reply = _motion_reply(execution_count=1)  # the executor's count only has B
    t0 = time.monotonic()
    assert mg.go(B_GOAL, wait=True, timeout=5.0) is True
    assert time.monotonic() - t0 < 2.0


def test_go_after_a_failed_plan_finishes(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node

    def fail(port, value):
        req = json.loads(bytes(value.to_pylist()).decode("utf-8"))
        return [_json_event("plan_status", {"plan_id": 1, "success": False, "message": "no path",
                                            "request_id": req["request_id"], "execute": True})]

    node.reply = fail
    assert mg.go(READY, wait=True, timeout=5.0) is False  # A: the plan fails, nothing executes
    node.reply = _motion_reply(execution_count=1)
    t0 = time.monotonic()
    assert mg.go(B_GOAL, wait=True, timeout=5.0) is True
    assert time.monotonic() - t0 < 2.0


def test_status_of_another_request_does_not_end_the_wait(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.go(READY, wait=False)
    mg.go(B_GOAL, wait=False)
    a, b = (r["request_id"] for r in node.sent_on("plan_request"))
    mg.handle_event(_done(a, execution_count=99))  # the count alone would end the wait
    assert mg._exec_done is False
    mg.handle_event(_done(b, execution_count=99))
    assert mg._exec_done is True and mg._exec_success is True


def test_execute_is_ended_by_its_own_request_id(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.go(READY, wait=False)  # cancelled by the stop: the executor never begins it
    mg.stop(wait=False)

    def reply(port, value):
        if port != "cartesian_trajectory":
            return []
        return [_done(node.sent_metadata[-1]["request_id"], execution_count=1)]

    node.reply = reply
    assert mg.execute([[0.0] * 4, B_GOAL], wait=True, timeout=1.0) is True
    assert mg._exec_request_id == node.sent_metadata[-1]["request_id"]


def test_status_without_request_id_uses_the_count(mg_fake_node):
    mg = mg_fake_node.mg  # an executor that does not report request ids
    mg.go(READY, wait=False)
    mg.handle_event(_status_event(execution_count=mg._expected_exec_count - 1, is_executing=False,
                                  state="succeeded", success=True))
    assert mg._exec_done is False
    mg.handle_event(_status_event(execution_count=mg._expected_exec_count, is_executing=False,
                                  state="succeeded", success=True))
    assert mg._exec_done is True and mg._exec_success is True


def test_plan_leaves_the_awaited_request_alone(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.go(READY, wait=False)
    a = node.sent_on("plan_request")[-1]["request_id"]
    node.reply = _planner_reply([[0.0] * 4, B_GOAL])
    ok, _ = mg.plan(B_GOAL, timeout=2.0)
    assert ok and mg._exec_request_id == a
