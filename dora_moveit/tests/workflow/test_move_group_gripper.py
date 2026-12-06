"""MoveGroup gripper API: send_gripper, gripper_result, set_gripper, open_gripper, close_gripper."""

import json

import pyarrow as pa
import pytest


def _ee_state(id=None, state="idle", position=0.5, target=None, fault=None):
    return {"kind": "gripper", "position": position, "target": target, "id": id, "state": state, "fault": fault}


def _gate_status(ee=None, dropped=None, latched=False):
    adapter = {"stamp": 0.0, "contract": "1.1", "mode": "setpoint", "timing": None, "enabled": True,
               "estop": None, "stop": None, "release": None, "execution": None, "fault": None}
    if ee is not None:
        adapter["end_effector"] = ee
    msg = {"stamp": 0.0, "mode": "local", "latched": latched, "latch_reason": "x" if latched else None,
           "dropped": 0, "last_drop": None, "adapter": adapter}
    if dropped is not None:
        msg["end_effector_dropped"] = dropped
    return {"type": "INPUT", "id": "gate_status",
            "value": pa.array(list(json.dumps(msg).encode("utf-8")), type=pa.uint8())}


def _ready(mg, **kw):
    mg.handle_event(_gate_status(ee=_ee_state(**kw)))


def test_set_gripper_reached(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    _ready(mg)
    rid = mg.send_gripper(1.0)
    assert node.sent_on("end_effector_request")[-1] == {"id": rid, "position": 1.0, "effort": None}
    assert mg.gripper_result(rid) is None
    mg.handle_event(_gate_status(ee=_ee_state(id=rid, state="reached")))
    assert mg.gripper_result(rid) == "reached"
    assert mg.gripper_state()["state"] == "reached"


def test_blocked_close_is_a_result(mg_fake_node):
    mg = mg_fake_node.mg
    _ready(mg)
    rid = mg.send_gripper(0.0)
    mg.handle_event(_gate_status(ee=_ee_state(id=rid, state="blocked")))
    assert mg.gripper_result(rid) == "blocked"


def test_adapter_refusal_is_refused(mg_fake_node):
    mg = mg_fake_node.mg
    _ready(mg)
    rid = mg.send_gripper(0.5)
    mg.handle_event(_gate_status(ee=_ee_state(id=rid, state="failed", fault="end_effector_refused:out_of_range")))
    assert mg.gripper_result(rid) == "refused"
    assert mg.last_error == "end_effector_refused:out_of_range"


def test_gate_drop_is_refused(mg_fake_node):
    mg = mg_fake_node.mg
    _ready(mg)
    rid = mg.send_gripper(0.5)
    mg.handle_event(_gate_status(ee=_ee_state(), dropped={"id": rid, "reason": "stop_pending"}))
    assert mg.gripper_result(rid) == "refused"
    assert mg.last_error == "end_effector_dropped:stop_pending"


def test_gate_drop_of_another_id_is_ignored(mg_fake_node):
    mg = mg_fake_node.mg
    _ready(mg)
    rid = mg.send_gripper(0.5)
    mg.handle_event(_gate_status(ee=_ee_state(), dropped={"id": "other", "reason": "stop_pending"}))
    assert mg.gripper_result(rid) is None


def test_superseded_command_returns_failed(mg_fake_node):
    mg = mg_fake_node.mg
    _ready(mg)
    rid = mg.send_gripper(0.5)
    mg.handle_event(_gate_status(ee=_ee_state(id=rid, state="moving")))
    assert mg.gripper_result(rid) is None
    mg.handle_event(_gate_status(ee=_ee_state(id="other", state="moving")))
    assert mg.gripper_result(rid) == "failed"
    assert mg.last_error == "superseded"


@pytest.mark.parametrize("position, effort", [(1.5, None), (float("nan"), None), (0.5, 2.0), (True, None),
                                              ("x", None), (0.5, "x")])
def test_bad_values_refused_locally(mg_fake_node, position, effort):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    _ready(mg)
    assert mg.set_gripper(position, effort) == "refused"
    assert mg.last_error.startswith("end_effector_refused:")
    assert node.sent_on("end_effector_request") == []


def test_bad_value_reasons(mg_fake_node):
    mg = mg_fake_node.mg
    _ready(mg)
    mg.set_gripper(1.5)
    assert mg.last_error == "end_effector_refused:out_of_range"
    mg.set_gripper(float("inf"))
    assert mg.last_error == "end_effector_refused:not_finite"
    mg.set_gripper("x")
    assert mg.last_error == "end_effector_refused:format"


def test_set_gripper_without_end_effector_refuses(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.handle_event(_gate_status(ee=None))
    assert mg.set_gripper(0.0) == "refused" and mg.last_error == "no_end_effector"
    assert node.sent_on("end_effector_request") == []


def test_set_gripper_waits_for_first_gate_status(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    node.events.append(_gate_status(ee=_ee_state()))
    assert mg.set_gripper(0.0, wait=False) == "sent"
    assert len(node.sent_on("end_effector_request")) == 1


def test_latched_gate_refuses_locally(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    mg.handle_event(_gate_status(ee=_ee_state(), latched=True))
    assert mg.set_gripper(0.0) == "refused"
    assert mg.last_error == "end_effector_dropped:estop_latched"
    assert node.sent_on("end_effector_request") == []


def test_set_gripper_wait_false_returns_sent(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    _ready(mg)
    assert mg.set_gripper(1.0, wait=False) == "sent"
    assert len(node.sent_on("end_effector_request")) == 1


def test_set_gripper_timeout_is_failed(mg_fake_node):
    mg = mg_fake_node.mg
    _ready(mg)
    assert mg.set_gripper(1.0, timeout=0.2) == "failed"
    assert mg.last_error == "end_effector_timeout"


def test_set_gripper_waits_for_the_result(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    _ready(mg)

    def reply(port, value):
        if port != "end_effector_request":
            return []
        rid = json.loads(bytes(value.to_pylist()).decode("utf-8"))["id"]
        return [_gate_status(ee=_ee_state(id=rid, state="blocked"))]

    node.reply = reply
    mg.last_error = "old"
    assert mg.set_gripper(0.0) == "blocked"
    assert mg.last_error == ""


def test_open_and_close_positions(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    _ready(mg)
    mg.open_gripper(wait=False)
    mg.close_gripper(effort=0.3, wait=False)
    first, second = node.sent_on("end_effector_request")
    assert (first["position"], first["effort"]) == (1.0, None)
    assert (second["position"], second["effort"]) == (0.0, 0.3)


@pytest.mark.parametrize("fault, error", [("estop", "estop"), ("stopped", "stopped"),
                                          ("over_temperature:gripper", "over_temperature:gripper"),
                                          (None, "end_effector_failed")])
def test_failed_end_sets_last_error_from_its_fault(mg_fake_node, fault, error):
    mg = mg_fake_node.mg
    _ready(mg)
    rid = mg.send_gripper(0.0)
    mg.last_error = "planning_failed"  # an older, unrelated error
    mg.handle_event(_gate_status(ee=_ee_state(id=rid, state="failed", fault=fault)))
    assert mg.gripper_result(rid) == "failed"
    assert mg.last_error == error


def test_set_gripper_failed_reports_the_adapters_fault(mg_fake_node):
    mg, node = mg_fake_node.mg, mg_fake_node.node
    _ready(mg)

    def reply(port, value):
        if port != "end_effector_request":
            return []
        rid = json.loads(bytes(value.to_pylist()).decode("utf-8"))["id"]
        return [_gate_status(ee=_ee_state(id=rid, state="failed", fault="stopped"))]

    node.reply = reply
    mg.last_error = "planning_failed"
    assert mg.set_gripper(0.0) == "failed"
    assert mg.last_error == "stopped"


def test_sending_a_gripper_command_clears_last_error(mg_fake_node):
    mg = mg_fake_node.mg
    _ready(mg)
    mg.last_error = "planning_failed"
    assert mg.set_gripper(1.0, wait=False) == "sent"
    assert mg.last_error == ""


def test_first_report_wait_keeps_to_a_short_timeout(mg_fake_node):
    import time

    mg, node = mg_fake_node.mg, mg_fake_node.node
    t0 = time.monotonic()
    assert mg.set_gripper(0.0, timeout=0.1) == "refused"  # no gate_status ever arrives
    assert time.monotonic() - t0 < 0.5
    assert mg.last_error == "no_end_effector" and node.sent_on("end_effector_request") == []
