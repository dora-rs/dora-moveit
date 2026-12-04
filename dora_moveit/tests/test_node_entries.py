import importlib
import sys
import types

import pytest

from dora_moveit.nodes import NODE_MODULES


def test_every_backbone_module_has_main():
    assert set(NODE_MODULES) == {
        "arm_gate", "planning_scene", "planner", "ik_solver", "trajectory_executor",
    }
    for node_id, mod in NODE_MODULES.items():
        assert callable(importlib.import_module(mod).main), node_id


def test_planner_type_selects_and_rejects(monkeypatch):
    from dora_moveit.nodes import planner

    called = []
    for name, tag in (
        ("planner_simple_op", "simple"),
        ("planner_ompl_with_collision_op", "ompl"),
    ):
        fake = types.ModuleType(f"dora_moveit.motion_planner.{name}")
        fake.main = lambda tag=tag: called.append(tag)
        monkeypatch.setitem(sys.modules, f"dora_moveit.motion_planner.{name}", fake)

    monkeypatch.setenv("PLANNER_TYPE", "ompl")
    planner.main()
    assert called == ["ompl"]
    monkeypatch.delenv("PLANNER_TYPE")
    planner.main()
    assert called[-1] == "simple"
    monkeypatch.setenv("PLANNER_TYPE", "rrt")
    with pytest.raises(ValueError, match="simple.*ompl"):
        planner.main()
    assert called == ["ompl", "simple"]
