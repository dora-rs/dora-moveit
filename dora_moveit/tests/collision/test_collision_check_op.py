"""``collision_check_op`` checks joint positions against the scene, the arm itself and a point cloud, using the
collision model of the arm description (ROBOT_DESCRIPTION); the operator is built directly, without dora."""

import ast
import json
import math
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import yaml
from dora_moveit.collision_detection import collision_check_op
from dora_moveit.collision_detection.collision_check_op import (
    CollisionCheckOperator,
    handle_event,
)
from dora_moveit.collision_detection.collision_lib import create_box

from ..conftest import _use_description

REPO = Path(__file__).resolve().parents[3]
REF_ARM = REPO / "tools/conformance/ref_arm_package/arms/ref_arm.arm.yaml"
HOME = [0.3, -0.4, 0.6, 0.0]


class FakeNode:
    """Records ``send_output`` calls as (output id, decoded JSON, metadata)."""

    def __init__(self):
        self.sent = []

    def send_output(self, output_id, data, metadata=None):
        raw = bytes(data.to_pylist()) if hasattr(data, "to_pylist") else bytes(data)
        self.sent.append((output_id, json.loads(raw.decode("utf-8"), parse_constant=_reject), metadata))


def _reject(token):
    raise ValueError(f"not valid JSON: {token}")


def json_value(obj):
    return pa.array(list(json.dumps(obj).encode("utf-8")), type=pa.uint8())


def event(port, value):
    return {"type": "INPUT", "id": port, "value": value}


@pytest.fixture
def op(monkeypatch):
    _use_description(monkeypatch, REF_ARM)
    return CollisionCheckOperator()


def center_of(op, label, q=HOME, which="middle"):
    """Center of one sphere with ``label`` at ``q`` (the middle one of its string by default)."""
    idx = [i for i, s in enumerate(op.model.spheres) if s.label == label]
    i = idx[len(idx) // 2] if which == "middle" else idx[-1]
    return op.model.sphere_centers(np.asarray(q, dtype=float))[i]


def add_box(op, name, position, size=0.1):
    op.process_scene_update({"action": "add", "object": {
        "name": name, "type": "box", "position": [float(v) for v in position], "dimensions": [size] * 3}})


def test_home_is_free(op):
    result = op.check(HOME)
    assert result["in_collision"] is False
    assert result["min_distance"] is None
    assert result["joint_positions"] == HOME
    assert "collision_info" not in result


def test_box_over_a_sphere(op):
    add_box(op, "box", center_of(op, "link3"))
    result = op.check(HOME)
    assert result["in_collision"] is True
    assert result["collision_info"] == {"object_a": "link3", "object_b": "box", "type": "environment"}
    assert result["min_distance"] < 0


def test_self_collision(op):
    rng = np.random.default_rng(0)
    lower, upper = np.asarray(op.config.JOINT_LOWER_LIMITS), np.asarray(op.config.JOINT_UPPER_LIMITS)
    for _ in range(5000):
        q = rng.uniform(lower, upper)
        if op.model.self_collisions(q):
            break
    else:
        pytest.fail("no self-colliding pose found")
    result = op.check(q)
    assert result["in_collision"] is True
    assert result["collision_info"]["type"] == "self-collision"
    a, b = op.model.self_collisions(q)[0]
    assert (result["collision_info"]["object_a"], result["collision_info"]["object_b"]) == (
        op.model.spheres[a].label, op.model.spheres[b].label)


def test_pointcloud_over_a_sphere(op):
    op.update_pointcloud(np.array([center_of(op, "tool", which="last")]))
    result = op.check(HOME)
    assert result["in_collision"] is True
    assert result["collision_info"] == {"object_a": "tool", "object_b": "pointcloud", "type": "pointcloud"}
    assert result["min_distance"] is None  # the scene is empty; the cloud does not count
    op.update_pointcloud(np.zeros((0, 3)))
    result = op.check(HOME)
    assert result["in_collision"] is False
    assert result["min_distance"] is None


def test_scene_reported_before_self_and_pointcloud(op):
    add_box(op, "box", center_of(op, "link3"))
    op.update_pointcloud(np.array([center_of(op, "tool", which="last")]))
    assert op.check(HOME)["collision_info"]["type"] == "environment"


def test_wrong_joint_count_reports_collision(op):
    result = op.check(np.zeros(3))
    assert result["in_collision"] is True
    assert "expected 4" in result["error"]
    assert "min_distance" not in result


def test_non_finite_request_reports_collision(op):
    for q in ([math.nan, 0, 0, 0], [0, math.inf, 0, 0]):
        result = op.check(q)
        assert result["in_collision"] is True
        assert result["error"]
        assert "min_distance" not in result


def test_check_request_event_sends_result(op):
    node = FakeNode()
    handle_event(op, node, event("check_request", pa.array(HOME, type=pa.float32())))
    handle_event(op, node, event("check_request", pa.array([math.nan, 0, 0, 0], type=pa.float32())))
    (port1, free, meta1), (port2, bad, meta2) = node.sent
    assert (port1, meta1, free["in_collision"]) == ("collision_result", {"in_collision": False}, False)
    assert free["joint_positions"] == pytest.approx(HOME)
    assert (port2, meta2, bad["in_collision"]) == ("collision_result", {"in_collision": True}, True)
    assert "error" in bad


def test_scene_broadcast_replaces_objects(op):
    add_box(op, "a", [1.0, 1.0, 1.0])
    obj = {"type": "box", "position": [1.0, -1.0, 1.0], "dimensions": [0.1, 0.1, 0.1]}
    op.process_scene_update({"world_objects": [dict(obj, name="b")], "version": 1})
    assert op.scene_info()["object_names"] == ["b"]
    op.process_scene_update({"world_objects": [dict(obj, name="c")], "version": 1})
    assert op.scene_info() == {"num_objects": 1, "object_names": ["b"]}
    op.process_scene_update({"action": "remove", "name": "b"})
    assert op.scene_info()["object_names"] == []


def test_scene_update_event_sends_scene_info(op):
    node = FakeNode()
    handle_event(op, node, event("scene_update", json_value(
        {"action": "add", "object": {"name": "a", "type": "sphere", "position": [1, 1, 1], "dimensions": [0.1]}})))
    assert [s[:2] for s in node.sent] == [("scene_info", {"num_objects": 1, "object_names": ["a"]})]
    handle_event(op, node, event("scene_update", json_value({"action": "clear"})))
    assert node.sent[-1][1] == {"num_objects": 0, "object_names": []}


def test_malformed_scene_update_keeps_scene(op, capsys):
    add_box(op, "a", [1.0, 1.0, 1.0])
    node = FakeNode()
    good = {"name": "b", "type": "box", "position": [1, -1, 1], "dimensions": [0.1, 0.1, 0.1]}
    for value in (
        b"not json",
        json_value({"action": "add", "object": {"name": "x"}}),
        json_value({"action": "remove"}),
        json_value({"world_objects": [good, {"name": "bad", "type": "box"}], "version": 5}),
        json_value({"world_objects": [dict(good, position=[1, 2])], "version": 6}),
        json_value([1, 2, 3]),
    ):
        handle_event(op, node, event("scene_update", value))
    assert op.scene_info()["object_names"] == ["a"]
    assert "scene_update" in capsys.readouterr().out
    # a rejected broadcast does not use up its version
    op.process_scene_update({"world_objects": [good], "version": 5})
    assert op.scene_info()["object_names"] == ["b"]


def test_bad_pointcloud_ignored(op, capsys):
    node = FakeNode()
    point = center_of(op, "tool", which="last")
    handle_event(op, node, event("pointcloud", pa.array(point, type=pa.float32())))
    assert op.check(HOME)["collision_info"]["type"] == "pointcloud"
    handle_event(op, node, event("pointcloud", pa.array(np.zeros(7), type=pa.float32())))
    assert "pointcloud" in capsys.readouterr().out
    assert op.check(HOME)["collision_info"]["type"] == "pointcloud"
    assert node.sent == []


def test_min_distance_matches_model(op):
    add_box(op, "far", [0.5, 0.5, 0.2])
    result = op.check(HOME)
    assert result["in_collision"] is False
    expected = op.model.env_clearance(np.array(HOME), [create_box("far", np.array([0.5, 0.5, 0.2]), np.full(3, 0.1))])
    assert expected[0] > 0
    assert result["min_distance"] == pytest.approx(expected[0])


def test_dual_labels(monkeypatch, tmp_path):
    ref = yaml.safe_load(REF_ARM.read_text())
    main = ref["chains"]["main"]

    def chain(y):
        return {"mount": {"parent": "world", "xyz": [0, y, 0], "rpy": [0, 0, 0]},
                **{k: main[k] for k in ("joints", "collision", "tool", "named_poses")}}

    dual = {"format": "arm_description", "version": "1.0", "name": "dual_ref_arm",
            "collision_margin": ref["collision_margin"], "chains": {"left": chain(0.4), "right": chain(-0.4)}}
    path = tmp_path / "dual_ref_arm.arm.yaml"
    path.write_text(yaml.safe_dump(dual, sort_keys=False))
    _use_description(monkeypatch, path)
    op = CollisionCheckOperator()
    assert op.model.num_joints == 8
    q = HOME + HOME
    assert op.check(q)["in_collision"] is False
    add_box(op, "box", center_of(op, "right/link3", q))
    result = op.check(q)
    assert result["in_collision"] is True
    assert result["collision_info"]["object_a"].startswith("right/")
    assert result["collision_info"]["type"] == "environment"
    assert "expected 8" in op.check(HOME)["error"]


def test_no_default_objects(op):
    assert op.scene_info() == {"num_objects": 0, "object_names": []}


def test_no_vendor_imports():
    """Only the core, its dependencies and a few standard modules are imported; no address is hard-coded."""
    source = Path(collision_check_op.__file__).read_text()
    allowed = {"dora", "dora_moveit", "numpy", "pyarrow", "scipy", "json", "traceback", "typing"}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            roots = [(node.module or "").split(".")[0]]
        else:
            continue
        assert set(roots) <= allowed, roots
    assert "192.168" not in source
    # a vendor SDK call starts with rm_; arm_model (the collision model module) does not count
    assert not re.search(r"\brm_", source)
