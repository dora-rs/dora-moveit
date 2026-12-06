"""Package manifest 1.2: provides.adapters.<name>.end_effector."""

import copy

import pytest

from dora_moveit.description.package import BUILTIN_PACKAGES, MANIFEST_FILE, PackageError, load_package
from tests.description.test_package_1_1 import PROVIDES_1_1, make_pkg, patch_manifest


def pkg_with(tmp_path, end_effector, adapter="ref_fake", version="1.2"):
    provides = copy.deepcopy(PROVIDES_1_1)
    provides["adapters"][adapter]["end_effector"] = end_effector
    return make_pkg(tmp_path, version=version, provides_extra=provides)


def test_adapter_declares_gripper(tmp_path):
    p = load_package(pkg_with(tmp_path, {"kind": "gripper"}))
    assert p.adapters["ref_fake"].end_effector == "gripper"
    assert p.adapters["ref_sim"].end_effector is None


def test_end_effector_needs_manifest_1_2(tmp_path):
    with pytest.raises(PackageError, match=r"end_effector.*1\.2"):
        load_package(pkg_with(tmp_path, {"kind": "gripper"}, version="1.1"))


def test_end_effector_refused_on_read_adapter(tmp_path):
    with pytest.raises(PackageError, match=r"ref_read\.end_effector.*read"):
        load_package(pkg_with(tmp_path, {"kind": "gripper"}, adapter="ref_read"))


@pytest.mark.parametrize("value,match", [
    ({"kind": "suction"}, "kind"),
    ({"kind": "gripper", "width": 1}, "width"),
    ({}, "kind"),
    ("gripper", "mapping"),
])
def test_end_effector_malformed_refused(tmp_path, value, match):
    with pytest.raises(PackageError, match=match):
        load_package(pkg_with(tmp_path, value))


def test_manifest_1_1_still_loads(tmp_path):
    p = load_package(make_pkg(tmp_path, provides_extra=copy.deepcopy(PROVIDES_1_1)))
    assert all(a.end_effector is None for a in p.adapters.values())


def test_builtin_ref_arm_declares_gripper():
    p = load_package(BUILTIN_PACKAGES["ref_arm"])
    assert p.adapters["ref_fake"].end_effector == "gripper"
    assert p.adapters["ref_fake"].env["REF_END_EFFECTOR"] == "gripper"
    assert p.adapters["ref_read"].end_effector is None and p.adapters["ref_sim"].end_effector is None
