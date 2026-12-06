"""The arm_api conformance judges on hand-made replies: no dora, no sockets."""

import uuid

import pytest

from dora_moveit.arm_api.capabilities import build_capabilities
from dora_moveit.conformance.arm_api.checks import (
    ARM_API_IDS,
    FAKE_IDS,
    MOTION_IDS,
    far_target,
    judge_capabilities,
    judge_status,
    still,
)
from dora_moveit.description.arm import load_arm_description
from tests.conftest import REF_ARM_DESCRIPTION


def test_ids():
    assert ARM_API_IDS == MOTION_IDS + FAKE_IDS and len(ARM_API_IDS) == len(set(ARM_API_IDS)) == 13
    assert all(i.startswith("arm_api.") for i in ARM_API_IDS)


def test_good_capabilities_pass():
    desc = load_arm_description(REF_ARM_DESCRIPTION)
    caps = build_capabilities(desc, "main", None, None, 30.0, 4001, 4002, str(uuid.uuid4()))
    assert judge_capabilities(caps, desc, "main", {"operator": 4001, "app": 4002}).status == "PASS"


def test_good_gripper_capabilities_with_the_app_port_off_pass():
    desc = load_arm_description(REF_ARM_DESCRIPTION)
    caps = build_capabilities(desc, "main", "gripper", None, 30.0, 4001, None, str(uuid.uuid4()))
    got = judge_capabilities(caps, desc, "main", {"operator": 4001, "app": None})
    assert got.status == "PASS", got.detail


@pytest.mark.parametrize("edit, word", [
    (lambda c: c.update(api="nav_api"), "api"),
    (lambda c: c["commands"]["release"].update(ports=["app", "operator"]), "release"),
    (lambda c: c["chains"][0]["joints"][0].update(upper=9.0), "j1"),
    (lambda c: c["commands"].pop("stop"), "stop"),
    (lambda c: c.update(ports={"operator": 1, "app": 2}), "ports"),
    (lambda c: c.update(units={"length": "m", "angle": "rad"}), "units"),
    (lambda c: c.update(resources=["arm", "gripper"]), "resources"),
    (lambda c: c.update(instance_id="not-a-uuid"), "instance_id"),
    (lambda c: c["limits"].update(motion_timeout_s=10.0), "description_sha256")])
def test_capabilities_faults_fail(edit, word):
    desc = load_arm_description(REF_ARM_DESCRIPTION)
    caps = build_capabilities(desc, "main", None, None, 30.0, 4001, 4002, str(uuid.uuid4()))
    edit(caps)
    got = judge_capabilities(caps, desc, "main", {"operator": 4001, "app": 4002})
    assert got.status == "FAIL" and word in got.detail


def test_capabilities_judge_names_every_fault():
    desc = load_arm_description(REF_ARM_DESCRIPTION)
    caps = build_capabilities(desc, "main", None, None, 30.0, 4001, 4002, str(uuid.uuid4()))
    caps.update(units={}, frames=["world"])
    del caps["tolerances"]
    got = judge_capabilities(caps, desc, "main", {"operator": 4001, "app": 4002})
    assert got.status == "FAIL"
    assert all(w in got.detail for w in ("units", "frames", "tolerances")), got.detail
    assert judge_capabilities("not a dict", desc, "main", {}).status == "FAIL"


IID = "0b5e3c1e-9d1f-4c55-8f3a-2d6f1a7b9c00"


def _status():
    return {"robot": "ref_arm", "instance_id": IID, "time": 1765000000.0, "stale": [],
            "joints": {"names": ["j1", "j2", "j3", "j4"], "positions": [0.3, -0.4, 0.6, 0.0], "age_s": 0.02},
            "tool_pose": {"position": [0.1, 0.2, 0.3], "orientation": [0.0, 0.0, 0.0, 1.0], "frame": "base",
                          "age_s": 0.02},
            "gripper": None,
            "gate": {"latched": False, "latch_reason": None, "age_s": 0.1, "stop": None, "estop_state": None},
            "motion": None, "gripper_motion": None}


def _edited(edit):
    s = _status()
    edit(s)
    return s


def test_status_judge():
    chain = load_arm_description(REF_ARM_DESCRIPTION).chains[0]
    assert judge_status(_status(), chain, IID).status == "PASS"
    for edit, word in [
            (lambda s: s.update(stale=["gate"]), "stale"),
            (lambda s: s["gate"].update(latched=True), "latched"),
            (lambda s: s["joints"].update(names=["j2", "j1", "j3", "j4"]), "names"),
            (lambda s: s.update(instance_id=str(uuid.uuid4())), "instance_id"),
            (lambda s: s["gate"].pop("stop"), "stop"),
            (lambda s: s["joints"].update(positions=[0.0, 0.0]), "positions"),
            (lambda s: s.pop("motion"), "motion")]:
        got = judge_status(_edited(edit), chain, IID)
        assert got.status == "FAIL" and word in got.detail, (word, got)
    assert judge_status(None, chain, IID).status == "FAIL"


def test_still():
    assert still([[0, 0], [0.001, 0], [0.002, 0.001]]) and not still([[0, 0], [0.01, 0]])
    assert not still([[0, 0], [0.003, 0]], eps=0.002)


def test_far_target():
    chain = load_arm_description(REF_ARM_DESCRIPTION).chains[0]
    assert far_target([0.3, -0.4, 0.6, 0.0], chain)[:2] == ("move_named", {"name": "ready"})
    assert far_target([0.3, -0.4, 0.6, 0.0], chain)[2] == [0.0, 0.5, -0.5, 1.0]
    kind, fields, q = far_target([0.3, -0.4, 0.6, 0.0], chain, min_rad=5.0)
    assert kind == "move_joints" and fields == {"positions": q}
    assert all(j.lower <= v <= j.upper for j, v in zip(chain.joints, q))
    # each joint 20 % of its range toward the middle of its range
    for j, start, v in zip(chain.joints, [0.3, -0.4, 0.6, 0.0], q):
        middle = (j.lower + j.upper) / 2
        assert abs(abs(v - start) - 0.2 * (j.upper - j.lower)) < 1e-9 and (v - start) * (middle - start) > 0
