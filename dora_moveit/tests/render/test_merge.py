import copy

import pytest

from dora_moveit.render.merge import (
    BACKBONE_IDS,
    CONTRACT_COMMAND_PORTS,
    MergeError,
    check_fragment,
    merge_nodes,
)

TICK = {"tick": "dora/timer/millis/50"}


def _cam(**kw):
    node = {"id": "cam", "path": "/x/cam.py"}
    node.update(kw)
    return node


def test_same_id_same_path_unions_ports():
    a = [_cam(outputs=["img"], inputs=dict(TICK))]
    b = [_cam(outputs=["depth"], inputs=dict(TICK))]
    assert merge_nodes([("a", a), ("b", b)])[0]["outputs"] == ["img", "depth"]


def test_outputs_union_keeps_first_seen_order_without_duplicates():
    a = [_cam(outputs=["img", "depth"])]
    b = [_cam(outputs=["depth", "info", "img"])]
    assert merge_nodes([("a", a), ("b", b)])[0]["outputs"] == ["img", "depth", "info"]


def test_node_order_is_first_appearance():
    a = [{"id": "x", "path": "p"}, {"id": "y", "path": "p"}]
    b = [{"id": "z", "path": "p"}, {"id": "x", "path": "p"}]
    assert [n["id"] for n in merge_nodes([("a", a), ("b", b)])] == ["x", "y", "z"]


def test_inputs_union():
    a = [_cam(inputs={"tick": "dora/timer/millis/50"})]
    b = [_cam(inputs={"s": "arm/arm_joint_state"})]
    merged = merge_nodes([("a", a), ("b", b)])[0]
    assert merged["inputs"] == {"tick": "dora/timer/millis/50", "s": "arm/arm_joint_state"}


def test_same_input_different_source_names_both_parts():
    a = [_cam(inputs={"tick": "dora/timer/millis/50"})]
    b = [_cam(inputs={"tick": "dora/timer/millis/100"})]
    with pytest.raises(MergeError, match=r"cam.*inputs\.tick.*\ba\b.*\bb\b"):
        merge_nodes([("a", a), ("b", b)])


def test_mapping_inputs_compared_as_whole_values():
    a = [_cam(inputs={"t": {"source": "n/o", "queue_size": 1}})]
    same = [_cam(inputs={"t": {"source": "n/o", "queue_size": 1}})]
    diff = [_cam(inputs={"t": {"source": "n/o", "queue_size": 2}})]
    assert merge_nodes([("a", a), ("b", same)])[0]["inputs"]["t"]["queue_size"] == 1
    with pytest.raises(MergeError, match=r"inputs\.t"):
        merge_nodes([("a", a), ("b", diff)])
    with pytest.raises(MergeError, match=r"inputs\.t"):
        merge_nodes([("a", a), ("b", [_cam(inputs={"t": "n/o"})])])


def test_same_id_different_path_fails():
    a = [{"id": "cam", "path": "/x/a.py"}]
    b = [{"id": "cam", "path": "/x/b.py"}]
    with pytest.raises(MergeError, match=r"cam.*path.*\ba\b.*\bb\b"):
        merge_nodes([("a", a), ("b", b)])


def test_same_id_different_args_fails_and_missing_args_is_empty():
    a = [{"id": "cam", "path": "p", "args": "-m one"}]
    b = [{"id": "cam", "path": "p", "args": "-m two"}]
    with pytest.raises(MergeError, match=r"cam.*args"):
        merge_nodes([("a", a), ("b", b)])
    c = [{"id": "cam", "path": "p"}]
    d = [{"id": "cam", "path": "p", "args": ""}]
    assert len(merge_nodes([("c", c), ("d", d)])) == 1


def test_env_union_and_conflict_fails():
    a = [_cam(env={"A": "1"})]
    b = [_cam(env={"B": "2"})]
    assert merge_nodes([("a", a), ("b", b)])[0]["env"] == {"A": "1", "B": "2"}
    c = [_cam(env={"A": "9"})]
    with pytest.raises(MergeError, match=r"cam.*env\.A.*\ba\b.*\bc\b"):
        merge_nodes([("a", a), ("c", c)])


def test_does_not_mutate_inputs():
    a = [_cam(outputs=["img"], env={"A": "1"})]
    b = [_cam(outputs=["depth"], env={"B": "2"})]
    before = copy.deepcopy((a, b))
    merge_nodes([("a", a), ("b", b)])
    assert (a, b) == before


def test_merge_is_generic_about_backbone_ids():
    out = merge_nodes([("core", [{"id": "arm_gate", "path": "p"}])])
    assert out[0]["id"] == "arm_gate"


@pytest.mark.parametrize("node", [
    {"id": "arm_gate", "path": "/x/g.py"},
    {"id": "app", "path": "/x/a.py"},
    {"id": "spy", "path": "/x/s.py", "outputs": ["estop"]},
    {"id": "spy", "path": "/x/s.py", "inputs": {"x": "arm/arm_status"}, "outputs": ["joint_setpoint"]},
])
def test_fragment_may_not_touch_backbone(node):
    with pytest.raises(MergeError, match="fragment:cam"):
        check_fragment("fragment:cam", [node])


@pytest.mark.parametrize("nid", BACKBONE_IDS)
def test_every_backbone_id_refused(nid):
    with pytest.raises(MergeError, match=nid):
        check_fragment("fragment:cam", [{"id": nid, "path": "p"}])


@pytest.mark.parametrize("port", CONTRACT_COMMAND_PORTS)
def test_every_command_port_output_refused(port):
    with pytest.raises(MergeError, match=port):
        check_fragment("fragment:cam", [{"id": "s", "path": "p", "outputs": [port]}])


def test_fragment_reading_arm_outputs_is_fine():
    check_fragment("fragment:cam", [{"id": "cam", "path": "/x/c.py", "inputs": {"s": "arm/arm_joint_state"}}])
