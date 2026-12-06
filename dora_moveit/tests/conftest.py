"""Shared fixtures: run a core node's code against an arm description (ROBOT_DESCRIPTION).

``load_config()`` refuses ROBOT_DESCRIPTION together with ROBOT_CONFIG_MODULE and caches per process, so the
fixtures unset ROBOT_CONFIG_MODULE and clear the cache for the test (restoring it afterwards). The tests pass
whether or not the caller sets ROBOT_CONFIG_MODULE. Registers the ``dora`` marker (tests that run real dataflows).
"""

import sys
from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE
from typing import Dict

import pytest

from dora_moveit.controller.messages import ChainState, JointState, chain_spec, encode
from dora_moveit.description.arm import load_arm_description

REPO = Path(__file__).resolve().parents[2]
REF_ARM_DESCRIPTION = REF_ARM_PACKAGE / "arms" / "ref_arm.arm.yaml"
DUAL_DESCRIPTION = Path(__file__).resolve().parent / "fixtures" / "dual_ref_arm.arm.yaml"
SIX_JOINT_DESCRIPTION = Path(__file__).resolve().parent / "fixtures" / "six_joint_arm.arm.yaml"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
if str(FIXTURES) not in sys.path:
    sys.path.insert(0, str(FIXTURES))  # my_arm_config for ROBOT_CONFIG_MODULE tests


def pytest_configure(config):
    # here, above every test directory, so that a single test file run from anywhere knows the marker
    config.addinivalue_line("markers", "dora: runs real dora dataflows (needs dora 1.1.x on PATH or in the "
                                       "interpreter's environment); slow")


def _use_description(monkeypatch, path: Path):
    import dora_moveit.config as config_module

    monkeypatch.delenv("ROBOT_CONFIG_MODULE", raising=False)
    monkeypatch.setenv("ROBOT_DESCRIPTION", str(path))
    monkeypatch.setattr(config_module, "_cached_config", None)  # restored after the test
    return chain_spec(load_arm_description(path))


@pytest.fixture
def ref_arm_description_env(monkeypatch):
    """ROBOT_DESCRIPTION = the single-chain reference arm description; returns its chain spec."""
    return _use_description(monkeypatch, REF_ARM_DESCRIPTION)


@pytest.fixture
def dual_description_env(monkeypatch):
    """ROBOT_DESCRIPTION = a two-chain description; returns its chain spec."""
    return _use_description(monkeypatch, DUAL_DESCRIPTION)


@pytest.fixture
def six_joint_description_env(monkeypatch):
    """ROBOT_DESCRIPTION = a single-chain six-joint test arm (for the IK tests); returns its chain spec."""
    return _use_description(monkeypatch, SIX_JOINT_DESCRIPTION)


class FakeArrow:
    """Stands in for a dora float Arrow value (to_numpy / to_pylist)."""

    def __init__(self, arr):
        self._arr = arr

    def to_numpy(self):
        return self._arr

    def to_pylist(self):
        return list(self._arr)


def arm_state_value(chains: Dict[str, Dict[str, float]]):
    """An arm_joint_state value: chain -> {joint name: position}, in the dict's order (not the description's)."""
    return encode(JointState(0.0, {
        c: ChainState(tuple(j), tuple(float(v) for v in j.values()), None) for c, j in chains.items()}))


def arm_state_event(chains: Dict[str, Dict[str, float]], port: str = "arm_joint_state") -> dict:
    return {"type": "INPUT", "id": port, "value": arm_state_value(chains)}


def zero_state(spec) -> Dict[str, Dict[str, float]]:
    return {c: {n: 0.0 for n in names} for c, names in spec.items()}
