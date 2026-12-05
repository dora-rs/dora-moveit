"""``load_config`` reads ROBOT_DESCRIPTION or ROBOT_CONFIG_MODULE (not both); a description gives a derived config."""

import numpy as np
import pytest

from dora_moveit.config import load_config
from dora_moveit.description.arm import load_arm_description
from dora_moveit.description.legacy import to_robot_config

from ..conftest import REF_ARM_DESCRIPTION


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
