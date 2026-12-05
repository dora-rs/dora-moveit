"""core_identity: git only for a real checkout of the core, else direct_url.json, else the version."""

import importlib.metadata
import json
import re
import subprocess
from pathlib import Path

import dora_moveit
from dora_moveit import identity
from dora_moveit.identity import core_identity, core_package_dirs

HEX40 = re.compile(r"[0-9a-f]{40}")


class _Dist:
    def __init__(self, text):
        self._text = text

    def read_text(self, name):
        return self._text if name == "direct_url.json" else None


def _no_distribution(monkeypatch):
    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(identity.importlib.metadata, "distribution", missing)


def test_identity_in_source_checkout():
    ident = core_identity()
    assert set(ident) == {"commit", "commit_source", "version", "path"}
    assert ident["commit_source"] == "git"
    assert HEX40.fullmatch(ident["commit"])
    pkg = Path(dora_moveit.__file__).resolve().parent
    assert (Path(ident["path"]) / "dora_moveit" / "dora_moveit").resolve() == pkg


def test_identity_inside_foreign_git_repo(tmp_path, monkeypatch):
    repo = tmp_path / "other"
    fake = repo / ".venv" / "lib" / "site-packages" / "dora_moveit"
    fake.mkdir(parents=True)
    env = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    (repo / "f").write_text("x")
    subprocess.run(["git", "-C", str(repo), "add", "f"], check=True)
    subprocess.run(["git", "-C", str(repo), *env, "commit", "-q", "-m", "x"], check=True)
    foreign = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
    _no_distribution(monkeypatch)
    ident = core_identity(fake)
    assert ident["commit_source"] != "git"
    assert ident["commit"] != foreign
    assert ident["path"] is None


def test_identity_from_direct_url(tmp_path, monkeypatch):
    commit = "ab" * 20
    text = json.dumps({"url": "https://github.com/dora-rs/dora-moveit",
                       "vcs_info": {"vcs": "git", "commit_id": commit}})
    monkeypatch.setattr(identity.importlib.metadata, "distribution", lambda name: _Dist(text))
    ident = core_identity(tmp_path)
    assert (ident["commit"], ident["commit_source"], ident["path"]) == (commit, "direct_url", None)


def test_identity_version_only(tmp_path, monkeypatch):
    _no_distribution(monkeypatch)
    ident = core_identity(tmp_path)
    assert ident["commit"] is None and ident["commit_source"] is None
    assert ident["version"] == "0.2.0"


def test_identity_direct_url_without_vcs_is_version_only(tmp_path, monkeypatch):
    monkeypatch.setattr(identity.importlib.metadata, "distribution",
                        lambda name: _Dist(json.dumps({"url": "file:///x", "dir_info": {"editable": True}})))
    assert core_identity(tmp_path)["commit"] is None


def test_core_package_dirs_has_dora_moveit():
    assert Path(dora_moveit.__file__).resolve().parent in core_package_dirs()


def test_package_commit_builtin_in_foreign_repo_agrees_in_render_and_report(tmp_path, monkeypatch):
    """A builtin package inside another git repository records the core commit in render.json and in the report."""
    import shutil

    from dora_moveit.conformance import cli as check_cli
    from dora_moveit.conformance import REF_ARM_PACKAGE
    from dora_moveit.description import package as package_mod
    from dora_moveit.render import cli as render_cli
    from dora_moveit.render import render as render_mod

    repo = tmp_path / "other"
    pkg = repo / ".venv" / "lib" / "dora_moveit" / "conformance" / "ref_arm_package"
    shutil.copytree(REF_ARM_PACKAGE, pkg, ignore=shutil.ignore_patterns("__pycache__"))
    env = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), *env, "commit", "-q", "-m", "x"], check=True)
    foreign = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
    core_commit = "cd" * 20
    monkeypatch.setitem(package_mod.BUILTIN_PACKAGES, "ref_arm", pkg)
    monkeypatch.setattr(identity, "core_identity",
                        lambda pkg_dir=None: {"commit": core_commit, "commit_source": "direct_url",
                                              "version": "0", "path": None})
    monkeypatch.setattr(render_mod, "core_identity", identity.core_identity)
    monkeypatch.setattr(check_cli, "core_identity", identity.core_identity)

    assert identity.package_commit(pkg) == core_commit
    assert identity.package_commit(repo) == foreign  # not a builtin package: its own checkout

    ws = tmp_path / "ws"
    assert render_cli.main(["--package", "builtin:ref_arm", "--flow", "ref_fake", "--workspace", str(ws)]) == 0
    rendered = json.loads(next(ws.rglob("render.json")).read_text())
    assert [p["commit"] for p in rendered["packages"]] == [core_commit]

    work = tmp_path / "chk"
    assert check_cli.main(["check", "--package", "builtin:ref_arm", "--arm", "ref_arm", "--level", "0",
                           "--workspace", str(work)]) == 0
    report = json.loads(next(work.rglob("report.json")).read_text())
    assert [p["commit"] for p in report["packages"]] == [core_commit]
    assert report["core_commit"] == core_commit
