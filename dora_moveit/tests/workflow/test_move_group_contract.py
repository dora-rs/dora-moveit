"""MoveGroup on the arm controller contract: joint state by name, confirmed stop, estop and release (A2)."""

import ast
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from ..conftest import arm_state_event, arm_state_value, zero_state
from .conftest import ScriptedNode, decode, gate_status_event

CORE = Path(__file__).resolve().parents[2] / "dora_moveit"


def _status_event(**status):
    return {"type": "INPUT", "id": "execution_status",
            "value": pa.array(list(json.dumps(status).encode("utf-8")), type=pa.uint8())}


# ------------------------------------------------------------------ joint state by name

def test_state_by_name_sets_current_joints(mg_fake_node):
    mg, spec = mg_fake_node.mg, mg_fake_node.spec
    names = spec["main"]
    values = {n: 0.1 * (i + 1) for i, n in enumerate(names)}
    shuffled = {n: values[n] for n in reversed(names)}  # message order differs from the description's
    mg.handle_event(arm_state_event({"main": shuffled}))
    assert mg.get_current_joint_values() == pytest.approx([values[n] for n in names])


def test_state_missing_joint_or_extra_chain_is_refused(mg_fake_node):
    mg, spec = mg_fake_node.mg, mg_fake_node.spec
    names = spec["main"]
    before = mg.get_current_joint_values()
    mg.handle_event(arm_state_event({"main": {n: 1.0 for n in names[:-1]}}))  # one joint missing
    assert mg.get_current_joint_values() == before
    mg.handle_event(arm_state_event({"main": {n: 1.0 for n in names}, "other": {"j": 0.0}}))  # extra chain
    assert mg.get_current_joint_values() == before
    mg.handle_event(arm_state_event({"main": {**{n: 1.0 for n in names[:-1]}, "bogus": 1.0}}))  # unknown joint
    assert mg.get_current_joint_values() == before


def test_legacy_joint_positions_is_ignored(mg_fake_node):
    mg = mg_fake_node.mg
    before = mg.get_current_joint_values()
    mg.handle_event({"type": "INPUT", "id": "joint_positions", "value": pa.array(np.ones(16), type=pa.float64())})
    assert mg.get_current_joint_values() == before


def test_move_group_needs_robot_description(monkeypatch):
    import dora_moveit.config as config_module
    from dora_moveit.workflow.move_group import MoveGroup

    monkeypatch.delenv("ROBOT_DESCRIPTION", raising=False)
    monkeypatch.setenv("ROBOT_CONFIG_MODULE", "my_arm_config")
    monkeypatch.setattr(config_module, "_cached_config", None)
    with pytest.raises(RuntimeError, match=r"needs an arm description \(ROBOT_DESCRIPTION\) \(only ROBOT_CONFIG_MODULE"):
        MoveGroup("arm", node=ScriptedNode())


def test_connect_timeout_names_the_refusal(ref_arm_description_env, monkeypatch):
    from dora_moveit.workflow import move_group as mod

    monkeypatch.setattr(mod, "CONNECT_TIMEOUT_S", 0.2)
    node = ScriptedNode([arm_state_event({"main": {"bogus": 0.0}})])
    with pytest.raises(RuntimeError, match=r"arm_joint_state.*unknown joints \['bogus'\]"):
        mod.MoveGroup("arm", node=node)


# ------------------------------------------------------------------ stop

def _answer_stop(state):
    def reply(port, value):
        if port != "stop_request":
            return []
        rid = decode(value)["id"]
        return [gate_status_event(stop={"id": rid, "state": "issued"}),
                gate_status_event(stop={"id": rid, "state": state})]
    return reply


def test_stop_returns_true_on_confirmed(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    node.reply = _answer_stop("confirmed")
    assert mg.stop() is True
    assert mg.stop() is True
    ids = [m["id"] for m in node.sent_on("stop_request")]
    assert len(ids) == 2 and ids[0] != ids[1]
    assert all(re.fullmatch(rf"mg-stop-{os.getpid()}-\d+", i) for i in ids)
    assert node.sent_on("plan_request") == []  # stop is no longer a plan to the current position


def test_stop_returns_false_on_failed_or_timeout(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    node.reply = _answer_stop("failed")
    assert mg.stop() is False

    # a confirmation for another stop id does not count; nothing for ours -> timeout
    node.reply = lambda port, value: [gate_status_event(stop={"id": "someone-else", "state": "confirmed"})]
    t0 = time.monotonic()
    assert mg.stop(timeout=0.3) is False
    assert time.monotonic() - t0 < 2.0

    node.reply = None
    assert mg.stop(timeout=0.2) is False


def test_stop_without_wait_sends_and_returns(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    assert mg.stop(wait=False) is True
    assert len(node.sent_on("stop_request")) == 1


# ------------------------------------------------------------------ estop / release

def test_estop_sends_reason(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    assert mg.estop() is None
    mg.estop("operator")
    assert node.sent_on("estop_request") == [{"reason": "move_group"}, {"reason": "operator"}]


def test_release_waits_for_unlatch(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.handle_event(gate_status_event(latched=False))  # an old status says unlatched: must not count
    mg.estop()

    def reply(port, value):
        if port == "release_request":
            return [gate_status_event(latched=True), gate_status_event(latched=False)]
        return []

    node.reply = reply
    assert mg.release() is True
    rel = node.sent_on("release_request")
    assert len(rel) == 1 and re.fullmatch(rf"mg-release-{os.getpid()}-\d+", rel[0]["id"])

    # the gate stays latched (refused) -> False after the timeout
    node.reply = lambda port, value: [gate_status_event(latched=True, last_drop="release_refused")]
    assert mg.release(timeout=0.3) is False

    # no gate_status at all after the request -> False, even though the last one seen said unlatched
    mg.handle_event(gate_status_event(latched=False))
    node.reply = None
    assert mg.release(timeout=0.2) is False


def test_release_when_not_latched_returns_true(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    node.reply = lambda port, value: [gate_status_event(latched=False, last_drop="release_not_latched")]
    t0 = time.monotonic()
    assert mg.release() is True
    assert time.monotonic() - t0 < 1.0


# ------------------------------------------------------------------ execution result

def test_execution_success_requires_succeeded_state(mg_fake_node):
    mg = mg_fake_node.mg
    for status, expected in [
        ({"is_executing": False, "state": "succeeded", "success": True}, True),
        ({"is_executing": False, "state": "stopped", "reason": "halt", "success": False}, False),
        ({"is_executing": False, "state": "failed", "reason": "no_feedback", "success": False}, False),
        ({"is_executing": False, "state": "succeeded"}, False),  # no success field: not a success
        ({"is_executing": False, "state": "failed", "success": True}, False),  # contradicting fields
    ]:
        mg.begin_motion_async([0.0, 0.5, -0.5, 1.0])
        mg.handle_event(_status_event(execution_count=mg._expected_exec_count, **status))
        assert mg._exec_done is True, status
        assert mg._exec_success is expected, status


# ------------------------------------------------------------------ DualMoveGroup

@pytest.fixture
def dual(dual_description_env):
    from dora_moveit.workflow.dual_move_group import DualMoveGroup

    spec = dual_description_env
    node = ScriptedNode([arm_state_event(zero_state(spec))])
    return DualMoveGroup(left_name="left", right_name="right", node=node), node, spec


def test_dual_state_by_name(dual):
    dmg, _node, spec = dual
    left, right = spec["left"], spec["right"]
    msg = {"right": {n: -0.1 * (i + 1) for i, n in reversed(list(enumerate(right)))},
           "left": {n: 0.1 * (i + 1) for i, n in reversed(list(enumerate(left)))}}
    dmg._node.events.append(arm_state_event(msg))
    dmg._poll_events(timeout=0.0)
    assert dmg._left_joints == pytest.approx([0.1 * (i + 1) for i in range(len(left))])
    assert dmg._right_joints == pytest.approx([-0.1 * (i + 1) for i in range(len(right))])
    assert len(dmg._current_joints) == len(left) + len(right)


def test_dual_stop_estop_release(dual):
    dmg, node, _spec = dual
    node.reply = _answer_stop("confirmed")
    assert dmg.stop() is True
    dmg.estop("both")
    assert node.sent_on("estop_request") == [{"reason": "both"}]
    node.reply = lambda port, value: [gate_status_event(latched=False)] if port == "release_request" else []
    assert dmg.release() is True


def test_dual_needs_its_chains(dual_description_env):
    from dora_moveit.workflow.dual_move_group import DualMoveGroup

    with pytest.raises(RuntimeError, match="no_such_chain"):
        DualMoveGroup(left_name="no_such_chain", node=ScriptedNode())


def test_dual_refuses_swapped_chain_names(dual_description_env):
    from dora_moveit.workflow.dual_move_group import DualMoveGroup

    # the description lists left first: naming them the other way round would swap the arms' targets
    with pytest.raises(RuntimeError, match="order"):
        DualMoveGroup(left_name="right", right_name="left", node=ScriptedNode())


def test_dual_refuses_description_with_other_chain_order(monkeypatch, tmp_path):
    import yaml

    from ..conftest import DUAL_DESCRIPTION, _use_description
    from dora_moveit.workflow.dual_move_group import DualMoveGroup

    data = yaml.safe_load(DUAL_DESCRIPTION.read_text())
    data["chains"] = dict(reversed(list(data["chains"].items())))  # right first
    path = tmp_path / "dual_reversed.arm.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    spec = _use_description(monkeypatch, path)
    assert list(spec) == ["right", "left"]
    with pytest.raises(RuntimeError, match="order"):
        DualMoveGroup(left_name="left", right_name="right", node=ScriptedNode([arm_state_event(zero_state(spec))]))
    # naming the chains in the description's order is accepted
    dmg = DualMoveGroup(left_name="right", right_name="left",
                        node=ScriptedNode([arm_state_event(zero_state(spec))]))
    assert dmg._current_joints is not None


# ------------------------------------------------------------------ IK seed and planning scene

def test_ik_seed_from_state_by_name(ref_arm_description_env):
    from dora_moveit.controller.state_input import StateInput

    spec = ref_arm_description_env
    names = spec["main"]
    reader = StateInput(spec, "IK")
    pos = reader.read(arm_state_value({"main": {n: float(i) for i, n in reversed(list(enumerate(names)))}}))
    assert list(pos) == ["main"]
    assert pos["main"].tolist() == [float(i) for i in range(len(names))]
    assert reader.read(arm_state_value({"main": {"bogus": 0.0}})) is None
    assert "bogus" in reader.last_error


def test_state_input_without_description_refuses():
    from dora_moveit.controller.state_input import StateInput

    reader = StateInput(None, "IK")
    assert reader.read(arm_state_value({"main": {"a": 0.0}})) is None
    assert "ROBOT_DESCRIPTION" in reader.last_error


def test_planning_scene_robot_state_by_chain(dual_description_env):
    from dora_moveit.motion_planner.planning_scene_op import PlanningSceneOperator

    spec = dual_description_env
    scene = PlanningSceneOperator()
    left = np.arange(len(spec["left"]), dtype=float)
    right = -left
    scene.update_from_chains({"left": left, "right": right})
    assert scene.robot_state.joint_positions_per_chain["left"].tolist() == left.tolist()
    assert scene.robot_state.joint_positions_per_chain["right"].tolist() == right.tolist()
    assert scene.robot_state.joint_positions.tolist() == left.tolist() + right.tolist()


def test_planning_scene_single_chain(ref_arm_description_env):
    from dora_moveit.motion_planner.planning_scene_op import PlanningSceneOperator

    scene = PlanningSceneOperator()
    q = np.linspace(0.1, 0.6, len(ref_arm_description_env["main"]))
    scene.update_from_chains({"main": q})
    assert scene.robot_state.joint_positions.tolist() == q.tolist()


# ------------------------------------------------------------------ boundary

LAYOUT_TOKENS = ("ARM_QPOS_START", "NUM_ACTUATORS", "ARM_ACTUATOR_START", "joints[13")
LAYOUT_EXEMPT = {CORE / "description" / "legacy.py", CORE / "description" / "tools" / "from_config.py"}  # docstrings say these fields are dropped


def test_no_layout_fields_in_core():
    hits = []
    for path in sorted(CORE.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if path in LAYOUT_EXEMPT:
            doc = ast.get_docstring(ast.parse(text), clean=False) or ""
            text = text.replace(doc, "", 1)
        for lineno, line in enumerate(text.splitlines(), 1):
            for token in LAYOUT_TOKENS:
                if token in line:
                    hits.append(f"{path.relative_to(CORE)}:{lineno}: {token}")
    assert not hits, "simulation layout fields in the core:\n" + "\n".join(hits)


def test_stop_with_an_explicit_id_sends_exactly_that_id(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    assert mg.stop(wait=False, id="arm-exec:f1:abcd1234") is True
    assert [m["id"] for m in node.sent_on("stop_request")] == ["arm-exec:f1:abcd1234"]
    assert mg.stop(wait=False) is True
    assert re.fullmatch(rf"mg-stop-{os.getpid()}-\d+", node.sent_on("stop_request")[1]["id"])


def test_stop_with_an_explicit_id_waits_for_that_id(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    node.reply = lambda port, value: [gate_status_event(stop={"id": "arm-exec:c1:abcd1234", "state": "confirmed"})]
    assert mg.stop(id="arm-exec:c1:abcd1234") is True
