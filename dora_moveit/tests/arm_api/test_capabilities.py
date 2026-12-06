import dataclasses
import hashlib
import json
import re
from pathlib import Path

import yaml

from dora_moveit.arm_api.capabilities import build_capabilities, commandable_chain, description_plain
from dora_moveit.arm_api.plans import Box
from dora_moveit.controller.messages import DEFAULTS
from dora_moveit.description.arm import load_arm_description
from tests.conftest import DUAL_DESCRIPTION, REF_ARM_DESCRIPTION

IID = "0b5e3c1e-9d1f-4c55-8f3a-2d6f1a7b9c00"


def test_reference_arm_capabilities():
    desc = load_arm_description(REF_ARM_DESCRIPTION)
    c = build_capabilities(desc, "main", None, None, 30.0, 9988, 9989, IID)
    assert set(c) == {"api", "version", "robot", "instance_id", "description_sha256", "resources", "chains",
                      "end_effector", "commands", "limits", "tolerances", "frames", "units", "ports"}
    assert (c["api"], c["version"], c["robot"], c["end_effector"]) == ("arm_api", "1.0", "ref_arm", None)
    assert (c["instance_id"], c["resources"]) == (IID, ["arm"])
    assert re.fullmatch(r"[0-9a-f]{64}", c["description_sha256"])
    (chain,) = c["chains"]
    assert chain["name"] == "main" and chain["commandable"] is True and chain["named_poses"] == ["home", "ready", "safe"]
    assert chain["joints"][1] == {"name": "j2", "lower": -1.5, "upper": 2.0, "velocity": 1.5}
    assert "gripper" not in c["commands"] and c["commands"]["release"]["ports"] == ["operator"]
    assert c["limits"] == {"max_relative_step_m": 0.10, "workspace": None, "motion_timeout_s": 30.0}
    assert c["tolerances"] == dataclasses.asdict(DEFAULTS)
    assert (c["frames"], c["units"], c["ports"]) == (["base"], {"position": "m", "angle": "rad"},
                                                     {"operator": 9988, "app": 9989})
    json.dumps(c)


def test_gripper_and_workspace_and_app_port_off():
    desc = load_arm_description(REF_ARM_DESCRIPTION)
    c = build_capabilities(desc, "main", "gripper", Box((0, -1, 0), (1, 1, 1)), 30.0, 9988, None, IID)
    assert c["end_effector"] == {"kind": "gripper"} and c["resources"] == ["arm", "gripper"]
    for cmd in ("gripper", "gripper_open", "gripper_close"):
        assert c["commands"][cmd]["ports"] == ["app", "operator"]
    assert c["limits"]["workspace"] == {"min": [0, -1, 0], "max": [1, 1, 1]}
    assert c["ports"]["app"] is None


def test_dual_description_lists_every_chain():
    desc = load_arm_description(DUAL_DESCRIPTION)
    assert commandable_chain(desc).name == "left"
    c = build_capabilities(desc, "left", None, None, 30.0, 9988, None, IID)
    assert [(ch["name"], ch["commandable"]) for ch in c["chains"]] == [("left", True), ("right", False)]


def test_description_sha256(tmp_path):
    desc = load_arm_description(REF_ARM_DESCRIPTION)
    base = build_capabilities(desc, "main", None, None, 30.0, 9988, 9989, IID)
    again = build_capabilities(load_arm_description(REF_ARM_DESCRIPTION), "main", None, None, 30.0, 4001, None,
                               "another-instance")
    assert again["description_sha256"] == base["description_sha256"]
    config = {k: base[k] for k in ("end_effector", "limits", "tolerances")}
    text = json.dumps({"description": description_plain(desc), "config": config}, sort_keys=True,
                      separators=(",", ":"), ensure_ascii=False)
    assert base["description_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    plain = description_plain(desc)
    assert plain["robot"] == "ref_arm" and plain["chains"][0]["named_poses"]["ready"] == [0.0, 0.5, -0.5, 1.0]
    assert plain["chains"][0]["joints"][0] == {"name": "j1", "lower": -2.8, "upper": 2.8, "velocity": 2.0}
    changed = yaml.safe_load(Path(REF_ARM_DESCRIPTION).read_text())
    changed["chains"]["main"]["named_poses"]["ready"][0] = 0.1
    (tmp_path / "changed.arm.yaml").write_text(yaml.safe_dump(changed))
    other = load_arm_description(tmp_path / "changed.arm.yaml")
    assert build_capabilities(other, "main", None, None, 30.0, 9988, 9989, IID)["description_sha256"] != \
        base["description_sha256"]
    for args in (("gripper", None, 30.0), (None, Box((0, -1, 0), (1, 1, 1)), 30.0), (None, None, 20.0)):
        assert build_capabilities(desc, "main", *args, 9988, 9989, IID)["description_sha256"] != \
            base["description_sha256"]
