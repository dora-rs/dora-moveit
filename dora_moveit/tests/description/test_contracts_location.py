"""The contracts and the reference arm package ship inside the dora_moveit package."""

from pathlib import Path

import pytest

import dora_moveit
from dora_moveit.conformance import REF_ARM_PACKAGE
from dora_moveit.description.arm import load_arm_description
from dora_moveit.description.versions import (
    CONTRACTS_ENV,
    PACKAGE_CONTRACTS,
    VersionError,
    contracts_dir,
    load_versions,
)

PKG_DIR = Path(dora_moveit.__file__).resolve().parent
REPO = PKG_DIR.parents[1]
REF_ARM = REF_ARM_PACKAGE / "arms" / "ref_arm.arm.yaml"


def test_contracts_dir_is_in_the_package(monkeypatch):
    monkeypatch.delenv(CONTRACTS_ENV, raising=False)
    assert contracts_dir() == PACKAGE_CONTRACTS
    assert PKG_DIR in PACKAGE_CONTRACTS.parents


def test_contracts_found_from_any_cwd(tmp_path, monkeypatch):
    monkeypatch.delenv(CONTRACTS_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    assert load_versions()["port_types"].version == (2, 3)
    load_arm_description(REF_ARM)


def test_contracts_env_without_versions_errors(tmp_path, monkeypatch):
    monkeypatch.setenv(CONTRACTS_ENV, str(tmp_path))
    with pytest.raises(VersionError, match=CONTRACTS_ENV):
        contracts_dir()


def test_one_copy_of_each_contract():
    assert not list((REPO / "contracts").glob("*.yaml"))
    assert (PACKAGE_CONTRACTS / "versions.yaml").is_file()
    assert (PACKAGE_CONTRACTS / "port_types.yaml").is_file()


def test_versions_unchanged(monkeypatch):
    monkeypatch.delenv(CONTRACTS_ENV, raising=False)
    got = {n: (v.version, v.fingerprint) for n, v in load_versions().items()}
    assert got == {
        "arm_description": ((1, 0), "969a59d006e3fd7d"),
        "package_manifest": ((1, 2), "7c42472eb68f8f4a"),
        "port_types": ((2, 3), "459f8cf714eb84d8"),
        "arm_controller_contract": ((1, 2), "970c4e30a7815030"),
        "arm_api": ((1, 0), None),
        "arm_exec": ((2, 0), "862d7d8398baa80c"),
    }


def test_ref_arm_package_in_the_package():
    assert (REF_ARM_PACKAGE / "dora_moveit_package.yaml").is_file()
    assert PKG_DIR in REF_ARM_PACKAGE.parents
    assert not (REPO / "tools" / "conformance" / "ref_arm_package").exists()
