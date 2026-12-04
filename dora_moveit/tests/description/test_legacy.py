"""Descriptions of the in-tree arms equal their Python config classes; load_config reads ROBOT_DESCRIPTION."""

import importlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from dora_moveit.config import is_dual_arm, load_config
from dora_moveit.description.arm import DescriptionError, load_arm_description, parse_arm_description
from dora_moveit.description.legacy import from_config_class, to_robot_config

REPO = Path(__file__).resolve().parents[3]
FIX = Path(__file__).parent / "fixtures" / "ref_arm.arm.yaml"

CONFIG_MODULES = [  # (module, class, description file)
    ("move_group_demo.config.gen72", "GEN72Config", "examples/move_group_demo/move_group_demo/config/gen72.arm.yaml"),
    ("move_group_demo.config.ur5e", "UR5eConfig", "examples/move_group_demo/move_group_demo/config/ur5e.arm.yaml"),
    ("move_group_demo.config.so101", "SO101Config", "examples/move_group_demo/move_group_demo/config/so101.arm.yaml"),
    ("move_group_demo.config.rebot", "RebotConfig", "examples/move_group_demo/move_group_demo/config/rebot.arm.yaml"),
    ("hunter_arm_demo.config.gen72", "GEN72Config", "examples/hunter_with_arm/hunter_arm_demo/config/gen72.arm.yaml"),
    ("dual_gen72_demo.config.dual_gen72", "DualGEN72Config",
     "examples/dual_gen72/dual_gen72_demo/config/dual_gen72.arm.yaml"),
    ("nano_pick_place.config.nano", "NanoConfig", "examples/nano_pick_place/nano_pick_place/config/nano.arm.yaml"),
    ("lebai_demo.config.lm3", "LM3Config", "examples/lebai_lm3/lebai_demo/config/lm3.arm.yaml"),
]
COMPARED = ["NUM_JOINTS", "JOINT_LOWER_LIMITS", "JOINT_UPPER_LIMITS", "JOINT_VELOCITY_LIMITS",
            "LINK_TRANSFORMS", "COLLISION_GEOMETRY", "COLLISION_MARGIN", "HOME_CONFIG", "SAFE_CONFIG", "NAMED_POSES"]
DUAL_COMPARED = ["ARM_CHAINS", "ARM_BASE_TRANSFORMS", "LINK_TRANSFORMS_PER_CHAIN", "COLLISION_GEOMETRY_PER_CHAIN",
                 "HOME_CONFIG_PER_CHAIN", "NAMED_POSES_PER_CHAIN"]


def assert_same(a, b, what):
    """Equal values; numbers and arrays compared with atol 1e-12, containers recursively."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), f"{what}: keys {sorted(a)} != {sorted(b)}"
        for k in a:
            assert_same(a[k], b[k], f"{what}[{k!r}]")
    elif isinstance(a, (list, tuple)) and not (a and isinstance(a[0], (int, float))):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), f"{what}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{what}[{i}]")
    elif isinstance(a, str):
        assert a == b, f"{what}: {a!r} != {b!r}"
    else:
        assert np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=1e-12), f"{what}: {a} != {b}"


@pytest.mark.parametrize("module,cls_name,yaml_path", CONFIG_MODULES)
def test_description_equals_python_class(module, cls_name, yaml_path):
    original = getattr(importlib.import_module(module), cls_name)
    derived = to_robot_config(load_arm_description(REPO / yaml_path))
    fields = list(COMPARED)
    if is_dual_arm(original):
        fields += DUAL_COMPARED
    if hasattr(original, "EE_OFFSET"):
        fields.append("EE_OFFSET")
    for f in fields:
        assert_same(getattr(original, f), getattr(derived, f), f)
    q = np.asarray(original.HOME_CONFIG, dtype=float)
    assert derived.is_config_valid(q) == original.is_config_valid(q)
    assert np.allclose(derived.clip_to_limits(q + 10), original.clip_to_limits(q + 10))
    lower, upper = derived.get_joint_limits()
    assert np.allclose(lower, original.JOINT_LOWER_LIMITS) and np.allclose(upper, original.JOINT_UPPER_LIMITS)


@pytest.mark.parametrize("module,cls_name,yaml_path", CONFIG_MODULES)
def test_committed_yaml_is_current(module, cls_name, yaml_path):
    original = getattr(importlib.import_module(module), cls_name)
    name = Path(yaml_path).name.split(".")[0]
    assert yaml.safe_load((REPO / yaml_path).read_text()) == from_config_class(original, name)


def test_lekiwi_safe_pose_outside_its_limits():
    # LeKiwi has no description: its SAFE_CONFIG puts Pitch at -1.75, outside [-1.747, 1.747]. When the class is
    # fixed this test fails: generate lekiwi.arm.yaml with tools/description/from_config.py and add it to
    # CONFIG_MODULES.
    from lekiwi_pick_place.config.lekiwi import LekiwiConfig

    with pytest.raises(DescriptionError, match=r"pose safe: joint Pitch = -1.75 is outside"):
        parse_arm_description(from_config_class(LekiwiConfig, "lekiwi"), "lekiwi")


def test_derived_config_has_joint_names_and_no_sim_layout():
    cfg = to_robot_config(load_arm_description(FIX))
    assert list(cfg.JOINT_NAMES) == ["joint1", "joint2", "joint3"]
    for sim_field in ("ARM_QPOS_START", "NUM_ACTUATORS", "ARM_ACTUATOR_START", "ARM_QPOS_START_PER_CHAIN"):
        assert not hasattr(cfg, sim_field), sim_field


def test_load_config_reads_description(monkeypatch, fresh_config_cache):
    monkeypatch.delenv("ROBOT_CONFIG_MODULE", raising=False)
    monkeypatch.setenv("ROBOT_DESCRIPTION", str(FIX))
    cfg = load_config()
    assert cfg.NUM_JOINTS == 3 and list(cfg.JOINT_NAMES) == ["joint1", "joint2", "joint3"]
    assert np.allclose(cfg.HOME_CONFIG, cfg.SAFE_CONFIG)


def test_load_config_both_set_rejected(monkeypatch, fresh_config_cache):
    monkeypatch.setenv("ROBOT_DESCRIPTION", str(FIX))
    monkeypatch.setenv("ROBOT_CONFIG_MODULE", "move_group_demo.config.ur5e")
    with pytest.raises(RuntimeError, match="ROBOT_DESCRIPTION.*ROBOT_CONFIG_MODULE|ROBOT_CONFIG_MODULE.*ROBOT_DESCRIPTION"):
        load_config()


def test_load_config_neither_set_names_both(monkeypatch, fresh_config_cache):
    monkeypatch.delenv("ROBOT_DESCRIPTION", raising=False)
    monkeypatch.delenv("ROBOT_CONFIG_MODULE", raising=False)
    with pytest.raises(RuntimeError, match="ROBOT_CONFIG_MODULE") as e:
        load_config()
    assert "ROBOT_DESCRIPTION" in str(e.value)


def test_load_config_module_path_unchanged(monkeypatch, fresh_config_cache):
    monkeypatch.delenv("ROBOT_DESCRIPTION", raising=False)
    monkeypatch.setenv("ROBOT_CONFIG_MODULE", "move_group_demo.config.ur5e")
    assert load_config().__name__ == "UR5eConfig"
