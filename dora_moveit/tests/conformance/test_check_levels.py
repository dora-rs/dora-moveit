"""The check command with L1 and L2 stubbed (no dora): core snapshot over the whole run, errors become FAIL, L1 env."""

import json
import shutil
import subprocess
from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

import pytest
import yaml

from dora_moveit.conformance import cli as run
from dora_moveit.conformance.arm_check.report import Check
from dora_moveit.conformance.arm_l1.run import write_dataflow

HERE = Path(__file__).resolve().parent
REF = REF_ARM_PACKAGE


def _main(tmp_path, level):
    return run.main(["check", "--package", str(REF), "--arm", "ref_arm", "--level", str(level),
                     "--workspace", str(tmp_path / "ws")])


def _report(tmp_path):
    return json.loads((tmp_path / "ws" / "conformance" / "ref_arm" / "report.json").read_text())


def _pass_l1(*args, **kwargs):
    return {"checks": [{"id": "L1", "status": "PASS", "detail": "stub"}], "failed": False}, [Check("L1", "PASS")]


def test_core_untouched_covers_l1_and_l2(tmp_path, monkeypatch, capsys):
    core = tmp_path / "core"
    core.mkdir()
    subprocess.run(["git", "-C", str(core), "init", "-q"], check=True)
    monkeypatch.setattr(run.CoreSnapshot, "of_core", classmethod(lambda cls: cls(core)))

    def writing_l2(*args, **kwargs):
        (core / "stray_from_l2.txt").write_text("x")
        return {"checks": [{"id": i, "status": "PASS", "detail": ""} for i in
                           ("L2.boot_still", "L2.reach", "L2.stop", "L2.estop", "L2.release", "L2.shutdown")]}

    monkeypatch.setattr(run, "run_level1", _pass_l1)
    monkeypatch.setattr(run, "run_l2", writing_l2)
    assert _main(tmp_path, 2) == 1
    rep = _report(tmp_path)
    core_check = next(c for c in rep["levels"]["L0"]["checks"] if c["id"] == "static.core_untouched")
    assert core_check["status"] == "FAIL" and "stray_from_l2.txt" in core_check["detail"]
    assert rep["level"] == "none"
    assert "FAIL static.core_untouched" in capsys.readouterr().out


def test_core_untouched_passes_a_clean_run(tmp_path, monkeypatch):
    core = tmp_path / "core"
    core.mkdir()
    subprocess.run(["git", "-C", str(core), "init", "-q"], check=True)
    monkeypatch.setattr(run.CoreSnapshot, "of_core", classmethod(lambda cls: cls(core)))
    monkeypatch.setattr(run, "run_level1", _pass_l1)
    assert _main(tmp_path, 1) == 0
    assert _report(tmp_path)["level"] == "L1"


@pytest.mark.parametrize("which", ["L1", "L2"])
def test_unexpected_error_in_a_level_is_a_fail_in_the_report(tmp_path, monkeypatch, which):
    def boom(*args, **kwargs):
        raise RuntimeError("boom in the level")

    monkeypatch.setattr(run, "run_level1", boom if which == "L1" else _pass_l1)
    monkeypatch.setattr(run, "run_l2", boom)
    assert _main(tmp_path, 2) == 1
    rep = _report(tmp_path)
    checks = rep["levels"][which]["checks"]
    assert checks and all(c["status"] == "FAIL" and "boom in the level" in c["detail"] for c in checks)
    assert rep["level"] == ("L0" if which == "L1" else "L1")


def _copy_ref(tmp_path, edit):
    root = tmp_path / "pkg"
    shutil.copytree(REF, root, ignore=shutil.ignore_patterns("__pycache__"))
    p = root / "dora_moveit_package.yaml"
    data = yaml.safe_load(p.read_text())
    edit(data)
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return root


def test_l1_gets_the_fake_adapters_env_with_pinned_variables(tmp_path, monkeypatch):
    def pin(data):
        fake = data["provides"]["adapters"]["ref_fake"]
        fake["env"] = {"REF_ENABLE": "0", "WHERE": "@PKG@/x"}
        fake["pinned"] = ["REF_ENABLE"]

    pkg = _copy_ref(tmp_path, pin)
    seen = {}

    def fake_run_l1(command, mode, description, work, env=None, **kwargs):
        seen.update(command=command, mode=mode, env=env)
        return {"failed": False, "level": "L1 PASS", "checks": []}

    monkeypatch.setattr(run, "run_l1", fake_run_l1)
    report, checks = run.run_level1([pkg], "ref_arm", tmp_path / "ws", tmp_path / "work", {})
    assert seen["env"]["REF_ENABLE"] == "0" and seen["env"]["WHERE"] == f"{pkg.resolve()}/x"
    assert "-m dora_moveit.controller.reference_setpoint" in seen["command"] and seen["mode"] == "setpoint"
    # ...and A2 writes that env into the adapter node, where it overrides a variable exported in the shell
    (tmp_path / "scn").mkdir()
    flow = yaml.safe_load(write_dataflow(tmp_path / "scn", "boot", "setpoint", {"path": "x"}, REF / "arms" /
                                         "ref_arm.arm.yaml", seen["env"]).read_text())
    assert next(n for n in flow["nodes"] if n["id"] == "arm")["env"]["REF_ENABLE"] == "0"


def test_l1_runs_with_the_fake_adapters_end_effector(tmp_path, monkeypatch):
    seen = []

    def fake_run_l1(command, mode, description, work, env=None, **kwargs):
        seen.append(kwargs.get("end_effector"))
        return {"failed": False, "level": "L1 PASS", "checks": []}

    monkeypatch.setattr(run, "run_l1", fake_run_l1)
    run.run_level1([REF], "ref_arm", tmp_path / "ws", tmp_path / "work", {})
    pkg = _copy_ref(tmp_path, lambda data: data["provides"]["adapters"]["ref_fake"].pop("end_effector"))
    run.run_level1([pkg], "ref_arm", tmp_path / "ws", tmp_path / "work", {})
    assert seen == ["gripper", None]


def test_l1_placeholder_errors_are_usage_errors(tmp_path):
    def bad(data):
        data["provides"]["adapters"]["ref_fake"]["env"] = {"M": "@MODEL@"}

    pkg = _copy_ref(tmp_path, bad)
    with pytest.raises(run.UsageError, match="@MODEL@"):
        run.run_level1([pkg], "ref_arm", tmp_path / "ws", tmp_path / "work", {})


def test_builtin_package_name_checks_like_the_path(tmp_path):
    assert run.main(["check", "--package", "builtin:ref_arm", "--arm", "ref_arm", "--level", "0",
                     "--workspace", str(tmp_path / "ws")]) == 0


def test_unknown_builtin_package_is_a_usage_error(tmp_path, capsys):
    assert run.main(["check", "--package", "builtin:nope", "--arm", "ref_arm", "--workspace", str(tmp_path)]) == 2
    assert "known: arm_command, ref_arm" in capsys.readouterr().err


def test_the_checks_l1_uses_a_lossless_probe(tmp_path, monkeypatch):
    # the check runs L1 only against the arm's kind: fake adapter, never hardware
    seen = []

    def fake_run_l1(command, mode, description, work, env=None, **kwargs):
        seen.append(kwargs.get("lossless_probe"))
        return {"failed": False, "level": "L1 PASS", "checks": []}

    monkeypatch.setattr(run, "run_l1", fake_run_l1)
    run.run_level1([REF], "ref_arm", tmp_path / "ws", tmp_path / "work", {})
    assert seen == [True]
