"""A scene object of a type other than box, cylinder or sphere is refused everywhere it is read: by the planning
scene on ``add``, by the ``ompl`` planner and by ``collision_check_op``. It is never checked as another shape."""

import re

import numpy as np
import pytest

from dora_moveit.collision_detection.collision_check_op import parse_object
from dora_moveit.motion_planner.planner_ompl_with_collision_op import PlannerOperator
from dora_moveit.motion_planner.planning_scene_op import PlanningSceneOperator

from ..conftest import REF_ARM_DESCRIPTION, _use_description

UNSUPPORTED = ["cube", "Box", "capsule", "mesh"]


def refusal(kind):
    return f"unsupported object type {kind!r} (supported: box, cylinder, sphere)"


def obj(name, kind="box", position=(0.3, 0.0, 0.05), dimensions=(0.1, 0.1, 0.1)):
    return {"name": name, "type": kind, "position": list(position), "dimensions": list(dimensions)}


@pytest.fixture
def scene(monkeypatch):
    _use_description(monkeypatch, REF_ARM_DESCRIPTION)
    return PlanningSceneOperator()


@pytest.fixture
def planner(monkeypatch):
    _use_description(monkeypatch, REF_ARM_DESCRIPTION)
    monkeypatch.delenv("PLANNER_COLLISION", raising=False)
    return PlannerOperator()


def obstacles(planner):
    return [(o.name, o.obj_type.value) for o in planner.planner.collision_checker.environment_objects]


# ---- planning scene ----

@pytest.mark.parametrize("kind", UNSUPPORTED)
def test_scene_refuses_unsupported_type(scene, kind):
    version = scene.scene_version
    result = scene.process_command({"action": "add", "object": obj("o", kind)})
    assert result == {"success": False, "action": "add", "error": refusal(kind), "scene_version": version}
    assert "o" not in scene.world_objects
    assert scene.scene_version == version


@pytest.mark.parametrize("kind", ["box", "cylinder", "sphere"])
def test_scene_accepts_supported_type(scene, kind):
    result = scene.process_command({"action": "add", "object": obj("o", kind)})
    assert result["success"] and "o" in scene.world_objects


# ---- ompl planner ----

@pytest.mark.parametrize("kind", UNSUPPORTED)
def test_planner_refuses_broadcast_with_unsupported_type(planner, kind):
    planner.process_scene_update({"world_objects": [obj("a")], "version": 1})
    message = f"object 'c': {refusal(kind)}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        planner.process_scene_update({"world_objects": [obj("b"), obj("c", kind)], "version": 2})
    # the whole broadcast is refused: the previous obstacles and version stay, none of the new objects is added
    assert obstacles(planner) == [("a", "box")]
    assert planner.last_scene_version == 1
    # the corrected broadcast, with the same version, is then applied
    planner.process_scene_update({"world_objects": [obj("b")], "version": 2})
    assert obstacles(planner) == [("b", "box")]
    assert planner.last_scene_version == 2


@pytest.mark.parametrize("kind", UNSUPPORTED)
def test_planner_refuses_single_add_with_unsupported_type(planner, kind):
    planner.process_scene_update({"world_objects": [obj("a")], "version": 1})
    with pytest.raises(ValueError, match="unsupported object type"):
        planner.process_scene_update({"action": "add", "object": obj("c", kind)})
    assert obstacles(planner) == [("a", "box")]


def test_planner_reads_supported_types(planner):
    planner.process_scene_update({"world_objects": [obj("b", "box"), obj("c", "cylinder"), obj("s", "sphere")],
                                  "version": 1})
    assert obstacles(planner) == [("b", "box"), ("c", "cylinder"), ("s", "sphere")]


# ---- collision_check_op ----

@pytest.mark.parametrize("kind", UNSUPPORTED)
def test_collision_check_refuses_unsupported_type(kind):
    with pytest.raises(ValueError) as exc:
        parse_object(obj("c", kind))
    assert str(exc.value) == f"object 'c': {refusal(kind)}"


@pytest.mark.parametrize("kind", ["box", "cylinder", "sphere"])
def test_collision_check_reads_supported_type(kind):
    assert parse_object(obj("o", kind)).obj_type.value == kind
    assert np.allclose(parse_object(obj("o", kind)).get_position(), [0.3, 0.0, 0.05])
