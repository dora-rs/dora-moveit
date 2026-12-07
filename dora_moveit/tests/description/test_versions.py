"""Interface version table (dora_moveit/contracts/versions.yaml) and version-range checks."""

import pytest

from dora_moveit.description.versions import (
    InterfaceVersion,
    VersionError,
    check_requires,
    fingerprint,
    load_versions,
    parse_range,
)


def test_range_contains():
    r = parse_range(">=1.0,<2")
    assert r.contains((1, 0)) and r.contains((1, 7))
    assert not r.contains((2, 0)) and not r.contains((0, 9))


def test_range_exact_and_bounds():
    assert parse_range("==1.2").contains((1, 2))
    assert not parse_range("==1.2").contains((1, 3))
    assert parse_range(">1.0,<=1.3").contains((1, 3))
    assert not parse_range(">1.0,<=1.3").contains((1, 0))


@pytest.mark.parametrize("bad", ["^1.0", "1.x", "", ">=1.0,,<2", ">=a", "1.0", ">=1.0.0"])
def test_bad_range_syntax_rejected(bad):
    with pytest.raises(VersionError, match="range"):
        parse_range(bad)


def test_check_requires_reports_both_sides():
    versions = {"arm_description": InterfaceVersion("arm_description", (1, 0), "dora-moveit", "d", None)}
    errors = check_requires({"arm_description": ">=1.2,<2"}, versions)
    assert len(errors) == 1
    assert ">=1.2,<2" in errors[0] and "1.0" in errors[0]


def test_check_requires_ok_is_empty():
    assert check_requires({"arm_description": ">=1.0,<2"}, load_versions()) == []


def test_check_requires_unknown_interface():
    errors = check_requires({"chassis_contract": ">=1.0,<2"}, load_versions())
    assert errors and "chassis_contract" in errors[0]


def test_check_requires_bad_range_is_an_error_not_a_pass():
    errors = check_requires({"arm_description": "1.x"}, load_versions())
    assert errors and "range" in errors[0]


def test_versions_file_loads():
    v = load_versions()
    assert set(v) == {"arm_description", "package_manifest", "port_types", "arm_controller_contract", "arm_api",
                    "arm_exec"}
    assert all(x.owner == "dora-moveit" for x in v.values())
    assert {n: x.version for n, x in v.items()} == {
        "arm_description": (1, 0), "package_manifest": (1, 2), "port_types": (2, 3),
        "arm_controller_contract": (1, 2), "arm_api": (1, 0), "arm_exec": (2, 0)}


def test_fingerprint_is_16_hex_and_order_free():
    a = fingerprint(["b", "a"])
    assert a == fingerprint(["a", "b"]) and len(a) == 16
    int(a, 16)
    assert a != fingerprint(["a", "c"])
