import math
import re
import uuid

import numpy as np
import pytest

from dora_moveit.arm_api.plans import Box
from dora_moveit.arm_api.server import ArmCommandConfig, handle, note_input, status_snapshot, step
from dora_moveit.description.arm import load_arm_description
from dora_moveit.workflow.cartesian import CartesianPath

from ..conftest import DUAL_DESCRIPTION
from .conftest import ask, called, fresh_gate, make_state

HOME = [0.3, -0.4, 0.6, 0.0]
READY = [0.0, 0.5, -0.5, 1.0]


def identity_fk(q):
    return np.array(q[:3], dtype=float), np.eye(3)


def motion(state, motion_id, now=0.0) -> dict:
    return ask(state, "app", now=now, cmd="motion", motion_id=motion_id)["motion"]


def test_reads_answer_on_both_ports_without_a_gate(state):
    for port in ("app", "operator"):
        assert ask(state, port, cmd="capabilities")["capabilities"]["api"] == "arm_api"
        r = ask(state, port, cmd="status", id="s1")
        assert r["ok"] and r["id"] == "s1" and "gate" in r["status"]["stale"]


def test_release_refused_on_the_app_port(state):
    fresh_gate(state, 0.0, latched=True)
    assert ask(state, "app", cmd="release")["result"] == "not_allowed" and called(state.driver, "release") == []


def test_motion_verbs_are_gated_on_both_ports(state):
    for port in ("app", "operator"):
        assert ask(state, port, now=0.0, cmd="move_named", name="ready")["result"] == "gate_unknown"
        fresh_gate(state, 0.0)
        assert ask(state, port, now=2.5, cmd="move_named", name="ready")["result"] == "gate_unknown"  # older than 2.0 s
        fresh_gate(state, 3.0, latched=True)
        assert ask(state, port, now=3.1, cmd="gripper_open")["result"] == "estop_active"
    assert called(state.driver, "begin_motion_async") == []


def test_move_named_ack_then_poll(state):
    fresh_gate(state, 0.0)
    r = ask(state, "app", cmd="move_named", name="ready", id="r1")
    assert (r["result"], r["motion_id"]) == ("ok", "r1")
    assert called(state.driver, "begin_motion_async")[-1][2] == {"joint_goal": READY, "execute": False}
    m = motion(state, "r1")
    assert (m["state"], m["phase"], m["executed"], m["resource"]) == ("ACTIVE", "planning", False, "arm")
    traj = [HOME, [0.15, 0.05, 0.05, 0.5], READY]
    state.driver.plan_answer = (True, traj, "")
    step(state, 0.1)
    assert called(state.driver, "execute")[-1][1][0] == traj
    assert motion(state, "r1")["phase"] == "executing"
    state.driver.exec_answer = True
    step(state, 0.2)
    m = motion(state, "r1")
    assert (m["state"], m["phase"], m["executed"]) == ("SUCCEEDED", "done", True)
    assert m["plan"]["points"] == 3 and m["plan"]["final_joints"] == READY and m["plan"]["duration_s"] > 0


def test_duplicate_motion_id_active_vs_history(gripper_state_):
    s = gripper_state_
    fresh_gate(s, 0.0)
    assert ask(s, "app", cmd="move_named", name="ready", id="r1")["motion_id"] == "r1"
    # still ACTIVE: busy comes before the duplicate check
    assert ask(s, "operator", cmd="move_named", name="ready", id="r1")["result"] == "busy"
    # the gripper slot is free, the id is the active arm motion's
    dup = ask(s, "app", cmd="gripper_open", motion_id="r1")
    assert (dup["result"], dup["reason"]) == ("refused", "duplicate_motion_id")
    assert len(called(s.driver, "begin_motion_async")) == 1 and called(s.driver, "send_gripper") == []
    s.driver.plan_answer = (True, [HOME, READY], "")
    step(s, 0.1)
    s.driver.exec_answer = True
    step(s, 0.2)
    before = motion(s, "r1")
    # finished, still in the history
    dup = ask(s, "app", cmd="move_relative", dz=0.01, motion_id="r1")
    assert (dup["result"], dup["reason"]) == ("refused", "duplicate_motion_id")
    assert motion(s, "r1") == before
    assert called(s.driver, "plan_relative_path") == []
    # 32 newer records push it out of the history: the id is free again
    s.driver.plan_answer = (True, [HOME, HOME], "")
    for n in range(32):
        assert ask(s, "app", cmd="move_named", name="home", plan_only=True, motion_id=f"p{n}")["ok"]
        step(s, 0.3)
    assert ask(s, "app", cmd="motion", motion_id="r1")["result"] == "not_found"
    assert ask(s, "app", cmd="move_named", name="ready", id="r1")["ok"]


def test_default_motion_ids_are_unique_within_a_tick(gripper_state_):
    s = gripper_state_
    s.wall = lambda: 1000.123
    fresh_gate(s, 0.0)
    a = ask(s, "app", cmd="move_named", name="ready")
    b = ask(s, "app", cmd="gripper_open")
    assert a["ok"] and b["ok"] and a["motion_id"] != b["motion_id"]
    assert re.fullmatch(r"m\d{1,8}", a["motion_id"]) and b["motion_id"].startswith(a["motion_id"] + "-")


def test_move_pose_orientation_is_reordered_for_move_group(state):
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_pose", position=[0.3, 0.0, 0.3], orientation=[0.0, 0.0, 0.70710678, 0.70710678])
    pose = called(state.driver, "set_pose_target")[-1][1][0]
    assert pose == pytest.approx([0.3, 0.0, 0.3, 0.70710678, 0.0, 0.0, 0.70710678])
    assert called(state.driver, "begin_motion_async")[-1][2] == {"execute": False}
    ask(state, "app", cmd="stop")
    ask(state, "app", cmd="move_pose", position=[0.3, 0.0, 0.3])
    assert called(state.driver, "set_pose_target")[-1][1][0] == pytest.approx([0.3, 0.0, 0.3])


def test_move_pose_orientation_is_normalised(state):
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_pose", position=[0.3, 0.0, 0.3], orientation=[0, 0, 2, 2])
    assert called(state.driver, "set_pose_target")[-1][1][0] == pytest.approx(
        [0.3, 0.0, 0.3, math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)])


def test_estop_with_a_bad_reason_still_latches(state):
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_named", name="ready", id="r1")
    for reason in (7, "x" * 1000):
        assert ask(state, "app", cmd="estop", reason=reason)["result"] == "ok"
    assert [c[1][0] for c in called(state.driver, "estop")] == ["arm_api", "x" * 64]
    m = motion(state, "r1")
    assert (m["state"], m["reason"]) == ("CANCELED", "estop")


def test_estop_reason_is_printable_ascii(state):
    # a client's reason travels to the gate, the executor and the adapter and into their logs
    reason = "a\nb\u00e9\ud800c\x7f\t" + "x" * 100
    assert ask(state, "app", cmd="estop", reason=reason)["result"] == "ok"
    sent = called(state.driver, "estop")[-1][1][0]
    assert sent == "a?b??c??" + "x" * 56 and len(sent) == 64
    assert ask(state, "app", cmd="estop", reason="operator stop 1")["ok"]
    assert called(state.driver, "estop")[-1][1][0] == "operator stop 1"


def test_stop_cancels_and_a_late_result_is_dropped(state):
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_named", name="ready", id="r1")
    state.driver.plan_answer = (True, [HOME, READY], "")
    step(state, 0.1)
    assert ask(state, "operator", cmd="stop")["result"] == "ok"
    assert called(state.driver, "stop")[-1][2] == {"wait": False}
    state.driver.exec_answer = True  # the execution's late answer
    step(state, 0.2)
    m = motion(state, "r1")
    assert (m["state"], m["reason"], m["executed"]) == ("CANCELED", "user", True)


def test_stop_during_planning_never_executes(state):
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_pose", position=[0.3, 0.0, 0.3], id="p1")
    ask(state, "app", cmd="stop")
    state.driver.plan_answer = (True, [HOME, READY], "")  # the late plan
    step(state, 0.1)
    assert called(state.driver, "execute") == []
    m = motion(state, "p1")
    assert (m["state"], m["reason"], m["executed"]) == ("CANCELED", "user", False)


def test_gate_stop_and_estop_state_pass_through(state):
    gate = lambda: ask(state, "app", now=0.1, cmd="status")["status"]["gate"]
    assert (gate()["stop"], gate()["estop_state"], gate()["latched"]) == (None, None, None)  # no gate_status yet
    fresh_gate(state, 0.0)  # gate_status without an adapter report
    assert (gate()["stop"], gate()["estop_state"]) == (None, None)
    adapter = {"stamp": 0.0, "contract": "1.1", "mode": "setpoint", "timing": None, "enabled": True,
               "estop": None, "stop": None, "release": None, "execution": None, "fault": None}
    fresh_gate(state, 0.0, adapter=adapter)
    assert (gate()["stop"], gate()["estop_state"]) == (None, None)
    fresh_gate(state, 0.0, adapter={**adapter, "stop": {"id": "s7", "state": "issued"}})
    assert gate()["stop"] == {"id": "s7", "state": "issued"}
    fresh_gate(state, 0.0, latched=True, adapter={**adapter, "stop": {"id": "s7", "state": "confirmed"},
                                                  "estop": {"reason": "arm_api", "state": "confirmed"}})
    g = gate()
    assert (g["stop"], g["estop_state"], g["latched"]) == ({"id": "s7", "state": "confirmed"}, "confirmed", True)


def test_status_never_changes_the_gate_status(state):
    adapter = {"stamp": 0.0, "estop": {"reason": "r", "state": "issued"}, "stop": {"id": "s1", "state": "issued"}}
    gate = fresh_gate(state, 0.0, adapter=adapter)
    snapshot = repr(gate)
    ask(state, "app", cmd="status")["status"]["gate"]["stop"]["state"] = "changed"
    assert repr(gate) == snapshot


def test_instance_id_and_description_sha256(ref_arm_description_env):
    a = make_state()
    caps = ask(a, "app", cmd="capabilities")["capabilities"]
    assert uuid.UUID(caps["instance_id"]).version == 4
    assert ask(a, "operator", cmd="capabilities")["capabilities"]["instance_id"] == caps["instance_id"]
    assert ask(a, "app", cmd="status")["status"]["instance_id"] == caps["instance_id"]
    b = make_state(config=ArmCommandConfig(operator_port=4001, app_port=None))  # a second start, other ports
    caps_b = ask(b, "app", cmd="capabilities")["capabilities"]
    assert caps_b["instance_id"] != caps["instance_id"]
    assert caps_b["description_sha256"] == caps["description_sha256"]
    assert caps_b["ports"] == {"operator": 4001, "app": None}


def test_move_pose_plan_must_end_at_the_requested_position(state):
    state.fk = identity_fk
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_pose", position=[0.0, 0.5, -0.5], id="p1")
    state.driver.plan_answer = (True, [HOME, [0.3, 0.0, 0.3, 0.0]], "")  # someone else's answer
    step(state, 0.1)
    m = motion(state, "p1")
    assert (m["state"], m["reason"]) == ("ABORTED", "plan_failed") and called(state.driver, "execute") == []
    ask(state, "app", cmd="move_pose", position=[0.0, 0.5, -0.5], id="p2")
    state.driver.plan_answer = (True, [HOME, [0.0, 0.5, -0.495, 1.0]], "")  # within 1 cm
    step(state, 0.2)
    assert motion(state, "p2")["phase"] == "executing"


def test_bad_requests_are_answered_not_raised(state):
    assert handle(b"not json", "app", state, 0.0)["result"] == "bad_request"
    r = handle(b'{"cmd": "fly", "id": "q"}', "app", state, 0.0)
    assert (r["result"], r["id"]) == ("bad_request", "q")


def test_motion_id_field_wins_over_id(state):
    fresh_gate(state, 0.0)
    assert ask(state, "app", cmd="move_named", name="ready", id="a", motion_id="b")["motion_id"] == "b"
    ask(state, "app", cmd="stop")
    assert re.fullmatch(r"m\d{1,8}", ask(state, "app", cmd="move_named", name="ready")["motion_id"])


SYNC_REFUSALS = [
    ("state", {"cmd": "move_named", "name": "nope"}, "unknown_name"),
    ("state", {"cmd": "move_joints", "positions": [9, 0, 0, 0]}, "limits"),
    ("state", {"cmd": "move_joints", "joints": {"j1": 9, "j2": 0, "j3": 0, "j4": 0}}, "limits"),
    ("state", {"cmd": "move_joints", "positions": [0, 0]}, "bad_params"),
    ("state", {"cmd": "move_joints", "joints": {"j1": 0}}, "bad_params"),
    ("state", {"cmd": "move_joints", "joints": {"j1": 0, "j2": 0, "j3": 0, "j4": 0, "j5": 0}}, "bad_params"),
    ("state", {"cmd": "move_pose", "position": [0.3, 0, 0.3], "orientation": [0, 0, 0, 0]}, "bad_params"),
    ("state", {"cmd": "move_relative", "dz": 0.2}, "step_too_long"),
    ("state", {"cmd": "move_relative", "dx": 0.08, "dy": 0.08}, "step_too_long"),
    ("state", {"cmd": "move_named", "name": "home", "chain": "nope"}, "bad_params"),
    ("gripper", {"cmd": "gripper", "position": 1.5}, "bad_params"),
    ("gripper", {"cmd": "gripper", "position": 0.5, "effort": -0.1}, "bad_params"),
    ("gripper", {"cmd": "gripper_close", "effort": 1.1}, "bad_params"),
    ("state", {"cmd": "gripper_open"}, "no_end_effector"),
    ("dual", {"cmd": "move_named", "name": "home", "chain": "right"}, "multi_chain"),
]


@pytest.mark.parametrize("which,msg,reason", SYNC_REFUSALS)
def test_synchronous_refusals(which, msg, reason, ref_arm_description_env):
    if which == "dual":
        s = make_state(description=load_arm_description(DUAL_DESCRIPTION), fk=identity_fk)
    else:
        s = make_state(config=ArmCommandConfig(end_effector="gripper" if which == "gripper" else None))
        s.driver.gripper = {"kind": "gripper"} if which == "gripper" else None
    fresh_gate(s, 0.0)
    r = ask(s, "app", **msg)
    assert (r["result"], r["reason"]) == ("refused", reason)
    for name in ("begin_motion_async", "set_pose_target", "plan_relative_path", "execute", "send_gripper"):
        assert called(s.driver, name) == []
    assert s.book.active_records() == []


def test_the_commandable_chain_may_be_named(ref_arm_description_env):
    s = make_state(description=load_arm_description(DUAL_DESCRIPTION), fk=identity_fk)
    fresh_gate(s, 0.0)
    assert ask(s, "app", cmd="move_named", name="home", chain="left")["ok"]


def test_busy_across_ports_and_separate_slots(gripper_state_):
    s = gripper_state_
    fresh_gate(s, 0.0)
    assert ask(s, "app", cmd="move_named", name="ready")["ok"]
    assert ask(s, "operator", cmd="move_named", name="home")["result"] == "busy"
    assert ask(s, "app", cmd="gripper_open")["result"] == "ok"
    assert ask(s, "operator", cmd="gripper_close")["result"] == "busy"
    assert len(called(s.driver, "begin_motion_async")) == 1 and len(called(s.driver, "send_gripper")) == 1


def test_plan_only_never_executes(state):
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_named", name="ready", plan_only=True, id="q1")
    state.driver.plan_answer = (True, [HOME, READY], "")
    step(state, 0.1)
    m = motion(state, "q1")
    assert (m["state"], m["executed"], m["plan_only"]) == ("SUCCEEDED", False, True)
    assert m["plan"]["final_joints"] == READY
    step(state, 0.2)
    assert called(state.driver, "execute") == []


@pytest.mark.parametrize("plan,execution,reason", [
    ((False, [], "ik_limits"), None, "ik_limits"),
    ((False, [], "ik_no_solution"), None, "ik_no_solution"),
    ((False, [], "plan_failed"), None, "plan_failed"),
    ((False, [], "bad_request"), None, "plan_failed"),
    ((True, [], ""), None, "plan_failed"),
    ((True, [HOME, READY], ""), False, "execution_failed"),
])
def test_failures_abort_with_their_reason(state, plan, execution, reason):
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_named", name="ready", id="f1")
    state.driver.plan_answer = plan
    step(state, 0.1)
    state.driver.exec_answer = execution
    step(state, 0.2)
    m = motion(state, "f1")
    assert (m["state"], m["reason"], m["phase"]) == ("ABORTED", reason, "done")


def test_move_relative_is_planned_in_the_request(state):
    fresh_gate(state, 0.0)
    state.driver.relative = CartesianPath([HOME, READY], 1.0, "", 0.1)
    r = ask(state, "app", cmd="move_relative", dz=0.05, id="d1")
    assert r["ok"] and called(state.driver, "plan_relative_path")[-1][1:] == (
        (0.0, 0.0, 0.05), {"max_relative_step_m": 0.10})
    m = motion(state, "d1")
    assert (m["state"], m["phase"], m["executed"]) == ("ACTIVE", "executing", True)
    assert called(state.driver, "execute")[-1] == ("execute", ([HOME, READY],), {"wait": False})
    state.driver.exec_answer = True
    step(state, 0.1)
    assert motion(state, "d1")["state"] == "SUCCEEDED"

    state.driver.relative = CartesianPath([HOME], 0.0, "joint_jump", 0.0)
    r = ask(state, "app", cmd="move_relative", dx=0.05, id="d2")
    assert r["result"] == "ok" and len(called(state.driver, "execute")) == 1
    m = motion(state, "d2")
    assert (m["state"], m["reason"]) == ("ABORTED", "joint_jump")


def test_move_relative_plan_only_and_zero_move(state):
    fresh_gate(state, 0.0)
    state.driver.relative = CartesianPath([HOME, READY], 1.0, "", 0.1)
    ask(state, "app", cmd="move_relative", dy=0.02, plan_only=True, id="d1")
    m = motion(state, "d1")
    assert (m["state"], m["executed"], m["plan"]["points"]) == ("SUCCEEDED", False, 2)
    state.driver.relative = CartesianPath([HOME], 1.0, "", 0.0)
    ask(state, "app", cmd="move_relative", id="d2")
    m = motion(state, "d2")
    assert (m["state"], m["executed"]) == ("SUCCEEDED", False)
    assert called(state.driver, "execute") == []


def test_workspace_box_aborts_before_anything_moves(ref_arm_description_env):
    s = make_state(config=ArmCommandConfig(workspace=Box((-1, -1, -1), (0.35, 1, 1))), fk=identity_fk)
    fresh_gate(s, 0.0)
    ask(s, "app", cmd="move_named", name="ready", id="w1")
    s.driver.plan_answer = (True, [HOME, [0.5, 0, 0, 0]], "")
    step(s, 0.1)
    m = motion(s, "w1")
    assert (m["state"], m["reason"]) == ("ABORTED", "workspace") and called(s.driver, "execute") == []
    ask(s, "app", cmd="move_named", name="ready", id="w2")
    s.driver.plan_answer = (True, [HOME, READY], "")
    step(s, 0.2)
    assert motion(s, "w2")["phase"] == "executing" and len(called(s.driver, "execute")) == 1


def test_workspace_box_checks_plan_only_and_relative_moves(ref_arm_description_env):
    s = make_state(config=ArmCommandConfig(workspace=Box((-1, -1, -1), (0.35, 1, 1))), fk=identity_fk)
    fresh_gate(s, 0.0)
    ask(s, "app", cmd="move_named", name="ready", plan_only=True, id="w1")
    s.driver.plan_answer = (True, [HOME, [0.5, 0, 0, 0]], "")
    step(s, 0.1)
    assert (motion(s, "w1")["state"], motion(s, "w1")["reason"]) == ("ABORTED", "workspace")
    s.driver.relative = CartesianPath([HOME, [0.5, 0, 0, 0]], 1.0, "", 0.2)
    ask(s, "app", cmd="move_relative", dx=0.05, id="w2")
    assert (motion(s, "w2")["state"], motion(s, "w2")["reason"]) == ("ABORTED", "workspace")
    assert called(s.driver, "execute") == []


def test_stop_with_a_motion_id(gripper_state_):
    s = gripper_state_
    fresh_gate(s, 0.0)
    ask(s, "app", cmd="move_named", name="ready", id="a1")
    ask(s, "app", cmd="gripper_close", id="g1")
    r = ask(s, "app", cmd="stop", motion_id="zz")
    assert r["result"] == "not_active" and called(s.driver, "stop") == []
    assert ask(s, "operator", cmd="stop", motion_id="g1")["result"] == "ok"
    assert len(called(s.driver, "stop")) == 1
    for mid in ("a1", "g1"):
        m = motion(s, mid)
        assert (m["state"], m["reason"]) == ("CANCELED", "user")
    assert ask(s, "app", cmd="stop", motion_id="a1")["result"] == "not_active"  # finished: no longer active


def test_stop_without_a_motion_still_stops(state):
    assert ask(state, "app", cmd="stop")["result"] == "ok" and len(called(state.driver, "stop")) == 1


def test_estop_is_always_accepted(state):
    r = ask(state, "app", cmd="estop")
    assert r["result"] == "ok" and called(state.driver, "estop") == [("estop", ("arm_api",), {})]


def test_estop_cancels_both_resources(gripper_state_):
    s = gripper_state_
    fresh_gate(s, 0.0)
    ask(s, "app", cmd="move_named", name="ready", id="a1")
    ask(s, "app", cmd="gripper_open", id="g1")
    assert ask(s, "app", cmd="estop", reason="operator")["ok"]
    assert called(s.driver, "estop")[-1][1] == ("operator",)
    assert [(motion(s, m)["state"], motion(s, m)["reason"]) for m in ("a1", "g1")] == [("CANCELED", "estop")] * 2


def test_observed_latch_settles_active_motions(state):
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_named", name="ready", id="r1")
    state.driver.plan_answer = (True, [HOME, READY], "")
    step(state, 0.1)
    fresh_gate(state, 0.2, latched=True)
    step(state, 0.3)
    m = motion(state, "r1")
    assert (m["state"], m["reason"]) == ("CANCELED", "estop")
    state.driver.exec_answer = True
    step(state, 0.4)
    assert motion(state, "r1")["state"] == "CANCELED"


def test_a_plan_arriving_while_latched_is_never_executed(state):
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_named", name="ready", id="r1")
    fresh_gate(state, 0.1, latched=True)
    state.driver.plan_answer = (True, [HOME, READY], "")
    step(state, 0.2)
    assert called(state.driver, "execute") == []
    assert (motion(state, "r1")["state"], motion(state, "r1")["reason"]) == ("CANCELED", "estop")


def test_a_plan_is_not_executed_while_the_gate_reads_latched(state):
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_named", name="ready", id="r1")
    fresh_gate(state, 0.0, latched=True)  # read at 2.5 s it is stale, so step does not settle on it first
    state.driver.plan_answer = (True, [HOME, READY], "")
    step(state, 2.5)
    assert called(state.driver, "execute") == []
    m = motion(state, "r1", now=2.5)
    assert (m["state"], m["reason"], m["executed"]) == ("CANCELED", "estop", False)


def test_release_on_the_operator_port(state):
    assert ask(state, "operator", cmd="release")["result"] == "gate_unknown"
    fresh_gate(state, 0.0, latched=True)
    assert ask(state, "operator", cmd="release")["result"] == "ok"
    assert called(state.driver, "release") == [("release", (), {"wait": False})]
    fresh_gate(state, 0.0, latched=True, mode="external")
    r = ask(state, "operator", cmd="release")
    assert (r["result"], r["reason"]) == ("refused", "external_gate") and len(called(state.driver, "release")) == 1
    assert ask(state, "operator", now=5.0, cmd="release")["result"] == "gate_unknown"


def test_motion_timeout(ref_arm_description_env):
    s = make_state(config=ArmCommandConfig(motion_timeout_s=1.0, end_effector="gripper"))
    s.driver.gripper = {"kind": "gripper"}
    fresh_gate(s, 0.0)
    ask(s, "app", cmd="move_named", name="ready", id="t1")
    ask(s, "app", now=0.5, cmd="gripper_open", id="g1")
    step(s, 0.9)
    assert called(s.driver, "stop") == []
    step(s, 1.5)
    assert called(s.driver, "stop") == [("stop", (), {"wait": False})]
    for mid in ("t1", "g1"):
        assert (motion(s, mid)["state"], motion(s, mid)["reason"]) == ("ABORTED", "timeout")


@pytest.mark.parametrize("answer,error,state_,reason,result", [
    ("reached", "", "SUCCEEDED", "", "reached"),
    ("blocked", "", "SUCCEEDED", "", "blocked"),
    ("failed", "stopped", "ABORTED", "failed", None),
    ("refused", "end_effector_dropped:stop_pending", "ABORTED", "refused:stop_pending", None),
    ("refused", "end_effector_refused:out_of_range", "ABORTED", "refused:out_of_range", None),
])
def test_gripper_outcomes(gripper_state_, answer, error, state_, reason, result):
    s = gripper_state_
    fresh_gate(s, 0.0)
    r = ask(s, "app", cmd="gripper", position=0.4, effort=0.5, id="g1")
    assert r["ok"] and called(s.driver, "send_gripper")[-1][1] == (0.4, 0.5)
    m = motion(s, "g1")
    assert (m["state"], m["phase"], m["resource"]) == ("ACTIVE", "executing", "gripper")
    step(s, 0.1)
    assert motion(s, "g1")["state"] == "ACTIVE"
    s.driver.gripper_answers["g1"] = answer
    s.driver.last_error = error
    step(s, 0.2)
    m = motion(s, "g1")
    assert (m["state"], m["reason"], m.get("result")) == (state_, reason, result)


def test_gripper_open_close_positions_and_refusal(gripper_state_):
    s = gripper_state_
    fresh_gate(s, 0.0)
    ask(s, "app", cmd="gripper_open")
    ask(s, "app", cmd="stop")
    ask(s, "app", cmd="gripper_close", effort=0.3)
    assert [c[1] for c in called(s.driver, "send_gripper")] == [(1.0, None), (0.0, 0.3)]
    ask(s, "app", cmd="stop")
    s.driver.send_gripper_error = "no_end_effector"
    r = ask(s, "app", cmd="gripper_open", id="g9")
    assert (r["result"], r["reason"]) == ("refused", "no_end_effector")
    assert ask(s, "app", cmd="motion", motion_id="g9")["result"] == "not_found"


def test_motion_lookup_and_history(state):
    fresh_gate(state, 0.0)
    assert ask(state, "app", cmd="motion", motion_id="nope")["result"] == "not_found"
    state.driver.plan_answer = (True, [HOME, READY], "")
    for n in range(33):
        assert ask(state, "app", cmd="move_named", name="ready", plan_only=True, motion_id=f"h{n}")["ok"]
        step(state, 0.1)
    assert ask(state, "app", cmd="motion", motion_id="h0")["result"] == "not_found"
    assert motion(state, "h1")["state"] == "SUCCEEDED" and motion(state, "h32")["state"] == "SUCCEEDED"


def test_status_snapshot(state):
    c, s_ = math.cos(math.pi / 2), math.sin(math.pi / 2)
    rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    state.fk = lambda q: (np.array([0.1, 0.2, 0.3]), rz)
    note_input(state, "arm_joint_state", 0.0)
    fresh_gate(state, 0.0)
    st = status_snapshot(state, 0.5)
    assert set(st) == {"robot", "instance_id", "time", "stale", "joints", "tool_pose", "gripper", "gate", "motion",
                       "gripper_motion"}
    assert st["joints"] == {"names": ["j1", "j2", "j3", "j4"], "positions": HOME, "age_s": 0.5}
    assert st["tool_pose"]["position"] == [0.1, 0.2, 0.3]
    assert st["tool_pose"]["orientation"] == pytest.approx([0.0, 0.0, 0.70710678, 0.70710678])
    assert (st["tool_pose"]["frame"], st["tool_pose"]["age_s"]) == ("base", 0.5)
    assert st["gripper"] is None and st["stale"] == []
    assert st["gate"] == {"latched": False, "latch_reason": None, "age_s": 0.5, "stop": None, "estop_state": None}
    assert (st["instance_id"], st["robot"]) == (state.instance_id, "ref_arm")
    assert (st["motion"], st["gripper_motion"]) == (None, None)
    assert isinstance(st["time"], float)
    assert status_snapshot(state, 3.0)["stale"] == ["joints", "tool_pose", "gate"]
    ask(state, "app", cmd="move_named", name="ready", id="r1")
    state.driver.plan_answer = (True, [HOME, READY], "")
    step(state, 0.6)
    state.driver.exec_answer = True
    step(state, 0.7)
    m = status_snapshot(state, 1.0)["motion"]
    assert (m["motion_id"], m["state"], m["age_s"]) == ("r1", "SUCCEEDED", 1.0)


def test_status_parts_never_received_are_null(state):
    st = status_snapshot(state, 0.0)
    assert st["joints"]["positions"] is None and st["joints"]["age_s"] is None
    assert st["tool_pose"]["position"] is None and st["tool_pose"]["orientation"] is None
    assert st["gate"] == {"latched": None, "latch_reason": None, "age_s": None, "stop": None, "estop_state": None}
    assert st["stale"] == ["joints", "tool_pose", "gate"]


def test_status_gripper(ref_arm_description_env):
    s = make_state(config=ArmCommandConfig(end_effector="gripper"))
    s.driver.gripper = None
    fresh_gate(s, 0.0)
    st = status_snapshot(s, 0.1)
    assert st["gripper"] is None and "gripper" in st["stale"]
    s.driver.gripper = {"kind": "gripper", "position": 0.5, "state": "moving"}
    st = status_snapshot(s, 0.1)
    assert st["gripper"] == {"kind": "gripper", "position": 0.5, "state": "moving", "age_s": 0.1}
    assert "gripper" not in st["stale"]
    assert "gripper" in status_snapshot(s, 2.5)["stale"]
    ask(s, "app", cmd="gripper_open", id="g1")
    assert status_snapshot(s, 0.2)["gripper_motion"]["motion_id"] == "g1"


def test_handle_returns_none_when_the_driver_raises(state):
    state.driver.raise_on = {"stop"}
    assert handle(b'{"cmd": "stop"}', "app", state, 0.0) is None


def test_no_record_when_the_motion_call_raises(state):
    fresh_gate(state, 0.0)
    state.driver.raise_on = {"begin_motion_async"}
    assert ask(state, "app", cmd="move_named", name="ready", id="r1") is None
    assert ask(state, "app", cmd="motion", motion_id="r1")["result"] == "not_found"
    state.driver.raise_on = set()
    assert ask(state, "app", cmd="move_named", name="ready", id="r1")["ok"]


def test_an_executing_motion_ended_by_an_error_sends_a_stop(state):
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_named", name="ready", id="r1")
    state.driver.plan_answer = (True, [HOME, READY], "")
    step(state, 0.1)
    assert motion(state, "r1")["executed"] is True and called(state.driver, "stop") == []
    state.driver.raise_on = {"execution_result", "stop"}  # the stop fails as well: step still does not raise
    step(state, 0.2)
    m = motion(state, "r1")
    assert (m["state"], m["reason"]) == ("ABORTED", "execution_failed")
    assert [c[2] for c in called(state.driver, "stop")] == [{"wait": False}]


def test_a_planning_motion_ended_by_an_error_sends_no_stop(state):
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_named", name="ready", id="r1")
    state.driver.raise_on = {"plan_result"}
    step(state, 0.1)
    assert motion(state, "r1")["state"] == "ABORTED" and called(state.driver, "stop") == []


def test_log_never_raises(monkeypatch):
    import io
    import sys

    from dora_moveit.arm_api import server

    strict = io.TextIOWrapper(io.BytesIO(), encoding="ascii", errors="strict")
    monkeypatch.setattr(sys, "stdout", strict)
    monkeypatch.setattr(sys, "stderr", strict)

    class NoText(Exception):
        def __str__(self):
            raise RuntimeError("no text")

    try:
        raise ValueError("caf\u00e9 \ud800")
    except ValueError as exc:
        server._log("stop \ud800 failed", exc)
    server._log("x", NoText())
    strict.flush()
    assert b"[arm_command] stop \\ud800 failed: ValueError: caf\\xe9 \\ud800" in strict.buffer.getvalue()


def test_step_never_raises(state):
    fresh_gate(state, 0.0)
    ask(state, "app", cmd="move_named", name="ready", id="r1")
    state.driver.raise_on = {"plan_result", "gate_status"}
    step(state, 0.1)
    assert motion(state, "r1")["state"] == "ABORTED"


CONFIG_CASES = [
    ({}, ArmCommandConfig()),
    ({"ARM_API_APP_PORT": "OFF"}, ArmCommandConfig(app_port=None)),
    ({"ARM_API_OPERATOR_PORT": "4001", "ARM_API_APP_PORT": "4002", "ARM_COMMAND_MOTION_TIMEOUT_S": "12.5"},
     ArmCommandConfig(operator_port=4001, app_port=4002, motion_timeout_s=12.5)),
    ({"ARM_COMMAND_WORKSPACE": "0,-1,0,1,1,1"}, ArmCommandConfig(workspace=Box((0, -1, 0), (1, 1, 1)))),
    ({"DORA_MOVEIT_END_EFFECTOR": "gripper"}, ArmCommandConfig(end_effector="gripper")),
    ({"DORA_MOVEIT_END_EFFECTOR": "", "ARM_COMMAND_WORKSPACE": ""}, ArmCommandConfig()),
]


@pytest.mark.parametrize("env,expected", CONFIG_CASES)
def test_config_from_env(env, expected):
    assert ArmCommandConfig.from_env(env) == expected


@pytest.mark.parametrize("env,names", [
    ({"ARM_API_OPERATOR_PORT": "4001", "ARM_API_APP_PORT": "4001"}, ("ARM_API_OPERATOR_PORT", "ARM_API_APP_PORT")),
    ({"ARM_API_APP_PORT": "9988"}, ("ARM_API_OPERATOR_PORT", "ARM_API_APP_PORT")),
    ({"ARM_API_OPERATOR_PORT": "0"}, ("ARM_API_OPERATOR_PORT",)),
    ({"ARM_API_APP_PORT": "70000"}, ("ARM_API_APP_PORT",)),
    ({"ARM_API_OPERATOR_PORT": "x"}, ("ARM_API_OPERATOR_PORT",)),
    ({"ARM_COMMAND_WORKSPACE": "1,2,3"}, ("ARM_COMMAND_WORKSPACE",)),
    ({"ARM_COMMAND_MOTION_TIMEOUT_S": "0"}, ("ARM_COMMAND_MOTION_TIMEOUT_S",)),
    ({"ARM_COMMAND_MOTION_TIMEOUT_S": "inf"}, ("ARM_COMMAND_MOTION_TIMEOUT_S",)),
    ({"ARM_COMMAND_MOTION_TIMEOUT_S": "soon"}, ("ARM_COMMAND_MOTION_TIMEOUT_S",)),
    ({"DORA_MOVEIT_END_EFFECTOR": "suction"}, ("DORA_MOVEIT_END_EFFECTOR",)),
])
def test_config_from_env_errors_name_the_variable(env, names):
    with pytest.raises(ValueError) as e:
        ArmCommandConfig.from_env(env)
    assert all(n in str(e.value) for n in names)


# ------------------------------------------------------------------ managed mode (arm-exec/2)

MANAGED = ArmCommandConfig(managed=True)
MOTION_VERBS = ("move_named", "move_joints", "move_pose", "move_relative", "gripper", "gripper_open", "gripper_close")
VALID = {"move_named": {"name": "ready"}, "move_joints": {"positions": [0.0, 0.0, 0.0, 0.0]},
         "move_pose": {"position": [0.1, 0.0, 0.2]}, "move_relative": {"dx": 0.01}, "gripper": {"position": 0.5}}


def test_unmanaged_is_the_default():
    assert ArmCommandConfig().managed is False
    assert ArmCommandConfig.from_env({}).managed is False
    assert ArmCommandConfig.from_env({"ARM_EXEC_CONFIG": "/some/file.json"}).managed is True
    assert ArmCommandConfig.from_env({"ARM_EXEC_CONFIG": ""}).managed is False


def test_managed_operator_port_refuses_motion_verbs(ref_arm_description_env):
    s = make_state(config=ArmCommandConfig(managed=True, end_effector="gripper"))
    fresh_gate(s, 0.0)
    for cmd in MOTION_VERBS:
        r = ask(s, "operator", cmd=cmd, **VALID.get(cmd, {}))
        assert r["result"] == "not_allowed" and "managed by arm-exec/2" in r["reason"], cmd
    assert called(s.driver, "begin_motion_async") == [] and called(s.driver, "send_gripper") == []


def test_managed_motion_refusal_does_not_need_a_gate(ref_arm_description_env):
    s = make_state(config=MANAGED)
    assert ask(s, "operator", cmd="move_named", name="ready")["result"] == "not_allowed"


def test_managed_keeps_the_other_verbs(ref_arm_description_env):
    s = make_state(config=MANAGED)
    fresh_gate(s, 0.0, latched=True)
    assert ask(s, "operator", cmd="status")["ok"] is True
    assert ask(s, "operator", cmd="capabilities")["ok"] is True
    assert ask(s, "operator", cmd="motion", motion_id="nope")["result"] == "not_found"
    assert ask(s, "operator", cmd="stop")["ok"] is True
    assert ask(s, "operator", cmd="estop", reason="x")["ok"] is True
    assert ask(s, "operator", cmd="release")["ok"] is True
    assert [c[0] for c in s.driver.calls if c[0] in ("stop", "estop", "release")] == ["stop", "estop", "release"]


def test_managed_capabilities_list_motion_verbs_with_no_ports(ref_arm_description_env):
    s = make_state(config=ArmCommandConfig(managed=True, end_effector="gripper"))
    commands = ask(s, "operator", cmd="capabilities")["capabilities"]["commands"]
    for cmd in MOTION_VERBS:
        assert commands[cmd]["ports"] == [] and commands[cmd]["params"], cmd
    assert commands["stop"]["ports"] == ["app", "operator"] and commands["release"]["ports"] == ["operator"]


def test_unmanaged_capabilities_are_unchanged(state):
    commands = ask(state, "operator", cmd="capabilities")["capabilities"]["commands"]
    assert commands["move_named"]["ports"] == ["app", "operator"]


def test_managed_adds_no_field_to_capabilities(ref_arm_description_env):
    managed = ask(make_state(config=MANAGED, instance_id="i"), "operator", cmd="capabilities")["capabilities"]
    plain = ask(make_state(instance_id="i"), "operator", cmd="capabilities")["capabilities"]
    assert set(managed) == set(plain) and managed["version"] == "1.0"


def test_arrival_tolerance_default_and_override(ref_arm_description_env):
    s = make_state()
    assert s.arrival_tolerance == 0.02
    assert s.capabilities["tolerances"]["arrival_tolerance"] == 0.02
    t = make_state(config=ArmCommandConfig(arrival_tolerance=0.04))
    assert t.arrival_tolerance == 0.04
    assert t.capabilities["tolerances"]["arrival_tolerance"] == 0.04


def test_arrival_tolerance_from_env():
    assert ArmCommandConfig.from_env({}).arrival_tolerance == 0.02
    assert ArmCommandConfig.from_env({"ARRIVAL_TOLERANCE": "0.04"}).arrival_tolerance == 0.04
    assert ArmCommandConfig.from_env({"ARRIVAL_TOLERANCE": " "}).arrival_tolerance == 0.02


@pytest.mark.parametrize("text", ["0", "-1", "nan", "inf", "x"])
def test_arrival_tolerance_errors_name_the_variable(text):
    with pytest.raises(ValueError, match="ARRIVAL_TOLERANCE"):
        ArmCommandConfig.from_env({"ARRIVAL_TOLERANCE": text})
