"""``builtin:<name>`` package names of a --package argument."""

from pathlib import Path

import pytest

from dora_moveit.description.package import BUILTIN_PACKAGES, PackageError, load_package, resolve_package_arg
from tests.conftest import REF_ARM_PACKAGE


def test_builtin_ref_arm():
    path = resolve_package_arg("builtin:ref_arm")
    assert path == BUILTIN_PACKAGES["ref_arm"] == REF_ARM_PACKAGE
    assert load_package(path).name


def test_builtin_unknown_name():
    with pytest.raises(PackageError) as exc:
        resolve_package_arg("builtin:foo")
    assert str(exc.value) == "unknown builtin package 'foo'; known: ref_arm"


def test_plain_path_unchanged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_package_arg("pkg/dir") == Path("pkg/dir")
    assert resolve_package_arg("pkg/dir").resolve() == tmp_path / "pkg" / "dir"


def test_render_cli_unknown_builtin_exits_2(capsys):
    import importlib.util
    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location("render_cli", root / "tools" / "render" / "render.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--package", "builtin:foo", "--list"]) == 2
    err = capsys.readouterr().err
    assert err.strip().count("\n") == 0 and "known: ref_arm" in err
