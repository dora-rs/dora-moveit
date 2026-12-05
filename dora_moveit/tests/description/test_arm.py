"""Arm description 1.0: format, strict loader, checks."""

import copy
from pathlib import Path

import pytest
import yaml

from dora_moveit.description.arm import (
    ARM_DESCRIPTION_FIELDS,
    DescriptionError,
    load_arm_description,
    parse_arm_description,
)
from dora_moveit.description.versions import VersionError, fingerprint, load_versions

FIX = Path(__file__).parent / "fixtures" / "ref_arm.arm.yaml"


def fixture_data():
    return yaml.safe_load(FIX.read_text())


def test_load_reference_arm():
    d = load_arm_description(FIX)
    assert d.version == (1, 0) and d.name == "ref_arm"
    c = d.chains[0]
    assert c.name == "main" and [j.name for j in c.joints] == ["joint1", "joint2", "joint3"]
    assert 1 <= len(c.collision) <= len(c.joints) + 1
    assert c.named_poses["safe"] == c.named_poses["home"]
    assert c.tool_xyz == (0.0, 0.0, 0.1)
    assert c.joints[1].effort is None and c.joints[0].acceleration == 5.0


def test_unknown_key_rejected():
    data = fixture_data()
    data["chains"]["main"]["joints"][0]["uper"] = 1.0
    with pytest.raises(DescriptionError, match=r"chains\.main\.joints\[0\]\.uper"):
        parse_arm_description(data)


def test_missing_required_key_rejected():
    data = fixture_data()
    del data["chains"]["main"]["joints"][2]["velocity"]
    with pytest.raises(DescriptionError, match=r"chains\.main\.joints\[2\]\.velocity"):
        parse_arm_description(data)


def test_lower_above_upper_rejected():
    data = fixture_data()
    j = data["chains"]["main"]["joints"][0]
    j["lower"], j["upper"] = 1.0, -1.0
    with pytest.raises(DescriptionError, match="joint1"):
        parse_arm_description(data)


def test_named_pose_out_of_limits_rejected():
    data = fixture_data()
    data["chains"]["main"]["named_poses"]["home"][0] = 99.0
    with pytest.raises(DescriptionError, match=r"home.*joint1"):
        parse_arm_description(data)


def test_pose_length_mismatch_rejected():
    data = fixture_data()
    data["chains"]["main"]["named_poses"]["home"].append(0.0)
    with pytest.raises(DescriptionError, match="home"):
        parse_arm_description(data)


def test_missing_home_rejected():
    data = fixture_data()
    data["chains"]["main"]["named_poses"] = {"safe": [0.0, 0.0, 0.0]}
    with pytest.raises(DescriptionError, match="home"):
        parse_arm_description(data)


def test_collision_more_than_links_rejected():
    data = fixture_data()
    data["chains"]["main"]["collision"].append({"link": "link4", "shape": "sphere", "size": [0.02]})
    with pytest.raises(DescriptionError, match="collision"):
        parse_arm_description(data)


def test_collision_empty_rejected():
    data = fixture_data()
    data["chains"]["main"]["collision"] = []
    with pytest.raises(DescriptionError, match="collision"):
        parse_arm_description(data)


def test_collision_fewer_than_links_accepted():
    # The core puts entry i on link i (base = link 0); links past the list have no geometry (a short collision list).
    data = fixture_data()
    data["chains"]["main"]["collision"].pop()
    assert len(parse_arm_description(data).chains[0].collision) == 3


def test_bad_joint_type_rejected():
    data = fixture_data()
    data["chains"]["main"]["joints"][0]["type"] = "continuous"
    with pytest.raises(DescriptionError, match="type"):
        parse_arm_description(data)


def test_duplicate_joint_name_rejected():
    data = fixture_data()
    data["chains"]["main"]["joints"][1]["name"] = "joint1"
    with pytest.raises(DescriptionError, match="joint1"):
        parse_arm_description(data)


def test_dual_chain_joint_count_mismatch_rejected():
    data = fixture_data()
    right = copy.deepcopy(data["chains"]["main"])
    right["joints"].pop()
    right["collision"].pop()
    for pose in right["named_poses"].values():
        pose.pop()
    data["chains"]["right"] = right
    with pytest.raises(DescriptionError, match="same number of joints"):
        parse_arm_description(data)


def test_dual_chain_loads():
    data = fixture_data()
    data["chains"]["right"] = copy.deepcopy(data["chains"]["main"])
    data["chains"]["right"]["mount"]["xyz"] = [0, -0.3, 0]
    d = parse_arm_description(data)
    assert [c.name for c in d.chains] == ["main", "right"]
    assert d.chains[1].mount_xyz == (0.0, -0.3, 0.0)


def test_wrong_format_rejected():
    data = fixture_data()
    data["format"] = "robot_profile"
    with pytest.raises(DescriptionError, match="format"):
        parse_arm_description(data)


def test_major_version_mismatch_rejected():
    data = fixture_data()
    data["version"] = "2.0"
    with pytest.raises(VersionError, match="2.0"):
        parse_arm_description(data)


def test_newer_minor_rejected():
    data = fixture_data()
    data["version"] = "1.3"
    with pytest.raises(VersionError, match="1.3"):
        parse_arm_description(data)


def test_error_names_the_file(tmp_path):
    data = fixture_data()
    data["collision_margin"] = "big"
    p = tmp_path / "bad.arm.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(DescriptionError, match="bad.arm.yaml"):
        load_arm_description(p)


def test_fingerprint_matches_versions_table():
    assert load_versions()["arm_description"].fingerprint == fingerprint(ARM_DESCRIPTION_FIELDS)


def test_joint_axis_optional_and_kept():
    data = fixture_data()
    data["chains"]["main"]["joints"][1]["axis"] = [0, 1, 0]
    c = parse_arm_description(data).chains[0]
    assert c.joints[0].axis is None and c.joints[1].axis == (0.0, 1.0, 0.0)


@pytest.mark.parametrize("bad", [[0, 0, 0], [0, 1], "z"])
def test_joint_axis_bad_rejected(bad):
    data = fixture_data()
    data["chains"]["main"]["joints"][1]["axis"] = bad
    with pytest.raises(DescriptionError, match=r"joints\[1\]\.axis"):
        parse_arm_description(data)


# Final review fixes: every accepted field takes effect, and a newer file gets the version error first.

def test_prismatic_joint_rejected():
    # The core models every joint as revolute: a prismatic joint would load and move wrongly.
    data = fixture_data()
    data["chains"]["main"]["joints"][0]["type"] = "prismatic"
    with pytest.raises(DescriptionError, match=r"joints\[0\]\.type"):
        parse_arm_description(data)


def _second_chain(data):
    right = copy.deepcopy(data["chains"]["main"])
    right["mount"]["xyz"] = [0, -0.3, 0]
    data["chains"]["right"] = right
    return right


@pytest.mark.parametrize("field,value", [("lower", -0.1), ("upper", 0.1), ("velocity", 1.0), ("effort", 5.0),
                                         ("acceleration", 1.0)])
def test_dual_chain_different_joint_limits_rejected(field, value):
    # The core applies the first chain's limits to every chain.
    data = fixture_data()
    _second_chain(data)["joints"][0][field] = value
    if field in ("lower", "upper"):
        for pose in data["chains"]["right"]["named_poses"].values():
            pose[0] = 0.0
    with pytest.raises(DescriptionError, match=rf"chains\.right.*{field}"):
        parse_arm_description(data)


def test_dual_chain_different_tool_rejected():
    data = fixture_data()
    _second_chain(data)["tool"] = {"xyz": [0, 0, 0.2]}
    with pytest.raises(DescriptionError, match=r"chains\.right\.tool"):
        parse_arm_description(data)


def test_single_chain_mount_must_be_identity():
    data = fixture_data()
    data["chains"]["main"]["mount"]["xyz"] = [1, 2, 3]
    with pytest.raises(DescriptionError, match=r"chains\.main\.mount"):
        parse_arm_description(data)


def test_mount_parent_must_be_world():
    data = fixture_data()
    _second_chain(data)["mount"]["parent"] = "torso"
    with pytest.raises(DescriptionError, match=r"chains\.right\.mount\.parent"):
        parse_arm_description(data)


def test_collision_link_names_follow_position():
    # Entry i is placed on link i whatever it is called: a name that says otherwise is an error.
    data = fixture_data()
    data["chains"]["main"]["collision"][2]["link"] = "link3"
    with pytest.raises(DescriptionError, match=r"collision\[2\]\.link"):
        parse_arm_description(data)


def test_newer_version_reported_before_unknown_top_level_key():
    data = fixture_data()
    data["version"] = "1.1"
    data["margin_v2"] = 0.1
    with pytest.raises(VersionError, match="1.1"):
        parse_arm_description(data)


def test_newer_major_reported_before_renamed_key():
    data = fixture_data()
    data["version"] = "2.0"
    data["margin"] = data.pop("collision_margin")
    with pytest.raises(VersionError, match="2.0"):
        parse_arm_description(data)
