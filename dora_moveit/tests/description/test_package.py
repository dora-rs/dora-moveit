"""Package manifest 1.0: requires is checked before any other file of the package is read."""

import shutil
from pathlib import Path

import pytest
import yaml

from dora_moveit.description.package import PACKAGE_MANIFEST_FIELDS, MANIFEST_FILE, PackageError, load_package
from dora_moveit.description.versions import fingerprint, load_versions

FIXTURES = Path(__file__).parent / "fixtures"


def copy_ok(tmp_path):
    root = tmp_path / "pkg"
    shutil.copytree(FIXTURES / "pkg_ok", root)
    return root


def edit_manifest(root, change):
    p = root / MANIFEST_FILE
    data = yaml.safe_load(p.read_text())
    change(data)
    p.write_text(yaml.safe_dump(data))


def test_load_ok_package():
    p = load_package(FIXTURES / "pkg_ok")
    assert p.name == "ref-arm-dora-node" and p.manifest_version == (1, 0)
    assert p.arm("ref_arm").name == "ref_arm"
    assert p.provides_arms["ref_arm"] == (FIXTURES / "pkg_ok" / "arms" / "ref_arm.arm.yaml").resolve()


def test_version_checked_before_files():
    with pytest.raises(PackageError) as e:
        load_package(FIXTURES / "pkg_needs_newer")
    msg = str(e.value)
    assert ">=1.2,<2" in msg and "1.0" in msg and "uper" not in msg


def test_manifest_unknown_key_rejected(tmp_path):
    root = copy_ok(tmp_path)
    edit_manifest(root, lambda d: d.update(requirs={}))
    with pytest.raises(PackageError, match="requirs"):
        load_package(root)


def test_manifest_major_mismatch_rejected(tmp_path):
    root = copy_ok(tmp_path)
    edit_manifest(root, lambda d: d.update(manifest_version="2.0"))
    with pytest.raises(PackageError) as e:
        load_package(root)
    assert "2.0" in str(e.value) and "1.2" in str(e.value)


def test_provides_path_outside_package_rejected(tmp_path):
    root = copy_ok(tmp_path)
    shutil.copy(FIXTURES / "ref_arm.arm.yaml", tmp_path / "x.arm.yaml")
    edit_manifest(root, lambda d: d["provides"]["arms"].update(ref_arm="../x.arm.yaml"))
    with pytest.raises(PackageError, match="outside"):
        load_package(root)


def test_unknown_arm_name_rejected():
    with pytest.raises(PackageError, match="no_such_arm"):
        load_package(FIXTURES / "pkg_ok").arm("no_such_arm")


def test_missing_manifest_names_the_file(tmp_path):
    with pytest.raises(PackageError, match=MANIFEST_FILE):
        load_package(tmp_path)


def test_bad_arm_file_reports_its_path(tmp_path):
    root = copy_ok(tmp_path)
    shutil.copy(FIXTURES / "pkg_needs_newer" / "arms" / "ref_arm.arm.yaml", root / "arms" / "ref_arm.arm.yaml")
    with pytest.raises(Exception, match=r"ref_arm\.arm\.yaml.*uper"):
        load_package(root).arm("ref_arm")


def test_fingerprint_matches_versions_table():
    assert load_versions()["package_manifest"].fingerprint == fingerprint(PACKAGE_MANIFEST_FIELDS)


def test_newer_manifest_reported_before_unknown_key(tmp_path):
    root = copy_ok(tmp_path)
    edit_manifest(root, lambda d: d.update(manifest_version="1.3", provides_drivers=[]))
    with pytest.raises(PackageError) as e:
        load_package(root)
    assert "1.3" in str(e.value) and "provides_drivers" not in str(e.value)


def test_unmet_requires_reported_before_unknown_key(tmp_path):
    root = copy_ok(tmp_path)
    edit_manifest(root, lambda d: (d["requires"].update(arm_description=">=1.2,<2"), d.update(extra=1)))
    with pytest.raises(PackageError) as e:
        load_package(root)
    assert ">=1.2,<2" in str(e.value) and "extra" not in str(e.value)
