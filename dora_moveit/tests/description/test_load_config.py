"""``load_config`` reads ROBOT_DESCRIPTION or ROBOT_CONFIG_MODULE (not both); a description gives a derived config."""

import numpy as np
import pytest

from dora_moveit.config import load_config
from dora_moveit.description.arm import load_arm_description, parse_arm_description
from dora_moveit.description.legacy import from_config_class, to_robot_config

from ..conftest import DUAL_DESCRIPTION, REF_ARM_DESCRIPTION


def test_derived_config_has_joint_names_and_no_sim_layout():
    cfg = to_robot_config(load_arm_description(REF_ARM_DESCRIPTION))
    assert list(cfg.JOINT_NAMES) == ["j1", "j2", "j3", "j4"]
    for sim_field in ("ARM_QPOS_START", "NUM_ACTUATORS", "ARM_ACTUATOR_START", "ARM_QPOS_START_PER_CHAIN"):
        assert not hasattr(cfg, sim_field), sim_field


def test_load_config_reads_description(monkeypatch, fresh_config_cache):
    monkeypatch.delenv("ROBOT_CONFIG_MODULE", raising=False)
    monkeypatch.setenv("ROBOT_DESCRIPTION", str(REF_ARM_DESCRIPTION))
    cfg = load_config()
    assert cfg.NUM_JOINTS == 4 and list(cfg.JOINT_NAMES) == ["j1", "j2", "j3", "j4"]
    assert np.allclose(cfg.HOME_CONFIG, cfg.SAFE_CONFIG)


def test_load_config_both_set_rejected(monkeypatch, fresh_config_cache):
    monkeypatch.setenv("ROBOT_DESCRIPTION", str(REF_ARM_DESCRIPTION))
    monkeypatch.setenv("ROBOT_CONFIG_MODULE", "my_arm_config")
    with pytest.raises(RuntimeError, match="ROBOT_DESCRIPTION.*ROBOT_CONFIG_MODULE|ROBOT_CONFIG_MODULE.*ROBOT_DESCRIPTION"):
        load_config()


def test_load_config_neither_set_names_both(monkeypatch, fresh_config_cache):
    monkeypatch.delenv("ROBOT_DESCRIPTION", raising=False)
    monkeypatch.delenv("ROBOT_CONFIG_MODULE", raising=False)
    with pytest.raises(RuntimeError, match="ROBOT_CONFIG_MODULE") as e:
        load_config()
    assert "ROBOT_DESCRIPTION" in str(e.value)


def test_load_config_module_path_unchanged(monkeypatch, fresh_config_cache):
    from my_arm_config import MyArmConfig

    monkeypatch.delenv("ROBOT_DESCRIPTION", raising=False)
    monkeypatch.setenv("ROBOT_CONFIG_MODULE", "my_arm_config")
    assert load_config() is MyArmConfig


_ARRAY_FIELDS = ("JOINT_LOWER_LIMITS", "JOINT_UPPER_LIMITS", "JOINT_VELOCITY_LIMITS", "EE_OFFSET", "HOME_CONFIG",
                 "SAFE_CONFIG")


def _assert_tf_equal(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert np.allclose(x["xyz"], y["xyz"]) and np.allclose(x["rpy"], y["rpy"])


def _assert_geometry_equal(a, b):
    assert [(s, list(np.round(z, 9))) for s, z in a] == [(s, list(np.round(z, 9))) for s, z in b]


def _assert_poses_equal(a, b):
    assert set(a) == set(b)
    for k in a:
        assert np.allclose(a[k], b[k]), k


def _assert_same_fields(mine, derived, joint_names=True):
    assert mine.NUM_JOINTS == derived.NUM_JOINTS
    if joint_names:
        assert list(mine.JOINT_NAMES) == list(derived.JOINT_NAMES)
    for f in _ARRAY_FIELDS:
        assert np.allclose(getattr(mine, f), getattr(derived, f)), f
    assert mine.COLLISION_MARGIN == pytest.approx(derived.COLLISION_MARGIN)
    _assert_tf_equal(mine.LINK_TRANSFORMS, derived.LINK_TRANSFORMS)
    _assert_geometry_equal(mine.COLLISION_GEOMETRY, derived.COLLISION_GEOMETRY)
    _assert_poses_equal(mine.NAMED_POSES, derived.NAMED_POSES)


def test_config_class_fixture_matches_reference_description():
    import my_arm_config

    derived = to_robot_config(load_arm_description(REF_ARM_DESCRIPTION))
    _assert_same_fields(my_arm_config.MyArmConfig, derived)


def test_from_config_class_round_trip():
    import my_arm_config

    data = from_config_class(my_arm_config.MyArmConfig, "ref_arm")
    back = to_robot_config(parse_arm_description(data))
    assert back.DESCRIPTION_NAME == "ref_arm"
    assert list(back.JOINT_NAMES) == ["joint1", "joint2", "joint3", "joint4"]
    _assert_same_fields(my_arm_config.MyArmConfig, back, joint_names=False)


def test_dual_chains_equal_reference_chain_apart_from_mount():
    ref = load_arm_description(REF_ARM_DESCRIPTION).chains[0]
    dual = load_arm_description(DUAL_DESCRIPTION)
    assert [c.name for c in dual.chains] == ["left", "right"]
    for chain in dual.chains:
        assert chain.joints == ref.joints
        assert chain.collision == ref.collision
        assert chain.tool_xyz == ref.tool_xyz
        assert chain.named_poses == ref.named_poses
    assert dual.chains[0].mount_xyz != dual.chains[1].mount_xyz
