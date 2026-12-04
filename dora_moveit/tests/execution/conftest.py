import copy
from pathlib import Path

import pytest
import yaml

from dora_moveit.description.arm import parse_arm_description

FIX = Path(__file__).parents[1] / "description" / "fixtures" / "ref_arm.arm.yaml"


@pytest.fixture
def ref_desc_no_accel():
    """The reference arm with every joint's acceleration removed."""
    data = copy.deepcopy(yaml.safe_load(FIX.read_text()))
    for chain in data["chains"].values():
        for joint in chain["joints"]:
            joint.pop("acceleration", None)
    return parse_arm_description(data)


@pytest.fixture
def ref_desc():
    return parse_arm_description(yaml.safe_load(FIX.read_text()))
