"""The conformance run on an installed core: the core's identity in the report, and the untouched check that never
looks at a git repository the installed copy happens to sit in."""

import json
import subprocess
from pathlib import Path

from dora_moveit import identity
from dora_moveit.conformance import REF_ARM_PACKAGE, cli
from dora_moveit.conformance.arm_check import static_checks
from dora_moveit.conformance.arm_check.static_checks import CoreSnapshot, core_untouched


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                   check=True, capture_output=True)


def test_core_untouched_installed_core(tmp_path, monkeypatch):
    repo = tmp_path / "foreign"
    pkg = repo / ".venv" / "lib" / "dora_moveit"
    (pkg / "__pycache__").mkdir(parents=True)
    (pkg / "mod.py").write_text("x = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    monkeypatch.setattr(static_checks, "core_identity", lambda pkg_dir=None: {"path": None})
    monkeypatch.setattr(static_checks, "core_package_dirs", lambda: [pkg])
    monkeypatch.setattr(static_checks, "_git_status", lambda root: (_ for _ in ()).throw(AssertionError("git used")))

    before = CoreSnapshot.of_core()
    (repo / "unrelated.txt").write_text("y")
    (pkg / "__pycache__" / "mod.pyc").write_text("cache")
    assert core_untouched(before, CoreSnapshot.of_core()).status == "PASS"

    (pkg / "mod.py").write_text("x = 22222\n")
    got = core_untouched(before, CoreSnapshot.of_core())
    assert got.status == "FAIL" and "mod.py" in got.detail


def _report(tmp_path, monkeypatch=None):
    assert cli.main(["check", "--package", "builtin:ref_arm", "--arm", "ref_arm", "--level", "0",
                     "--workspace", str(tmp_path / "ws")]) == 0
    return json.loads((tmp_path / "ws" / "conformance" / "ref_arm" / "report.json").read_text())


def test_report_core_fields(tmp_path):
    rep = _report(tmp_path)
    assert {"core_commit", "core_commit_source", "core_version"} <= set(rep)
    assert rep["core_commit_source"] == "git" and rep["core_commit"]
    assert rep["core_version"]


def test_builtin_package_commit_is_core(tmp_path, monkeypatch):
    fake = lambda pkg_dir=None: {  # noqa: E731
        "commit": "c" * 40, "commit_source": "direct_url", "version": "9.9", "path": None}
    monkeypatch.setattr(cli, "core_identity", fake)
    monkeypatch.setattr(identity, "core_identity", fake)  # package_commit reads it from there
    rep = _report(tmp_path)
    assert rep["core_commit"] == "c" * 40 and rep["core_commit_source"] == "direct_url"
    assert rep["packages"][0]["commit"] == rep["core_commit"]
    assert Path(rep["packages"][0]["path"]) == REF_ARM_PACKAGE.resolve()
