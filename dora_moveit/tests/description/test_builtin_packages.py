"""``builtin:<name>`` package names of a --package argument."""

from pathlib import Path

import pytest

from dora_moveit.description.package import BUILTIN_PACKAGES, PackageError, load_package, resolve_package_arg
from tests.conftest import REF_ARM_PACKAGE


def test_builtin_ref_arm():
    path = resolve_package_arg("builtin:ref_arm")
    assert path == BUILTIN_PACKAGES["ref_arm"] == REF_ARM_PACKAGE
    assert load_package(path).name


def test_builtin_arm_command_loads():
    pkg = load_package(resolve_package_arg("builtin:arm_command"))
    app = pkg.apps["arm_command"]
    assert app.module == "dora_moveit.nodes.arm_command" and app.uses == ("move_group",)
    assert app.inputs == {"tick": "dora/timer/millis/50", "arm_status": "arm/arm_status"}
    assert {k: v.default for k, v in app.vars.items()} == {
        "ARM_API_OPERATOR_PORT": "9988", "ARM_API_APP_PORT": "9989", "ARM_COMMAND_WORKSPACE": "",
        "ARM_COMMAND_MOTION_TIMEOUT_S": "30", "ARM_EXEC_CONFIG": ""}
    assert pkg.manifest_version == (1, 2)
    assert not pkg.adapters and not pkg.fragments and not pkg.flows


def test_builtin_unknown_name():
    with pytest.raises(PackageError) as exc:
        resolve_package_arg("builtin:foo")
    assert str(exc.value) == "unknown builtin package 'foo'; known: arm_command, ref_arm"


def test_plain_path_unchanged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_package_arg("pkg/dir") == Path("pkg/dir")
    assert resolve_package_arg("pkg/dir").resolve() == tmp_path / "pkg" / "dir"


def test_render_cli_unknown_builtin_exits_2(capsys):
    from dora_moveit.render import cli as mod

    assert mod.main(["--package", "builtin:foo", "--list"]) == 2
    err = capsys.readouterr().err
    assert err.strip().count("\n") == 0 and "known: arm_command, ref_arm" in err
