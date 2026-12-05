"""The CI workflow has the jobs and steps the release notes promise; the wheel scan works."""

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
BOUNDARY = Path(__file__).resolve().parent / "test_boundary.py"


def _load():
    if not WORKFLOW.is_file():
        pytest.skip("no workflow file in this tree")
    text = WORKFLOW.read_text(encoding="utf-8")
    return text, yaml.safe_load(text)


def test_ci_workflow_shape():
    text, wf = _load()
    triggers = wf.get("on", wf.get(True))
    assert "push" in triggers and "pull_request" in triggers
    assert wf["permissions"]["contents"] == "read"
    jobs = wf["jobs"]
    assert {"test", "wheel", "dora"} <= set(jobs)
    assert {"3.10", "3.11"} <= set(jobs["test"]["strategy"]["matrix"]["python"])
    outside = [
        s for s in jobs["wheel"]["steps"]
        if "runner.temp" in str(s.get("working-directory", ""))
        or "cd ${{ runner.temp }}" in str(s.get("run", ""))
    ]
    assert outside, "the wheel job never leaves the repository"
    assert "dora-rs==1.1.0" in text and "dora-rs-cli==1.1.0" in text
    assert "secrets." not in text
    for job in jobs.values():
        assert "timeout-minutes" in job


def _wheel(path, name):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(name, "x = 1\n")
    return str(path)


def _scan(*wheels):
    return subprocess.run(
        [sys.executable, str(BOUNDARY), "--wheel", *wheels],
        capture_output=True, text=True,
    )


def test_boundary_wheel_scan(tmp_path):
    clean = _wheel(tmp_path / "clean-1-py3-none-any.whl", "pkg/mod.py")
    assert _scan(clean).returncode == 0
    bad_name = _wheel(tmp_path / "bad-1-py3-none-any.whl", "pkg/ur5e_model.py")
    result = _scan(bad_name)
    assert result.returncode == 1
    assert "ur5e" in result.stdout
    bad_text = tmp_path / "text-1-py3-none-any.whl"
    with zipfile.ZipFile(bad_text, "w") as zf:
        zf.writestr("pkg/mod.py", "# drives the Realman arm\n")
    assert _scan(str(bad_text)).returncode == 1
    assert _scan(str(clean), bad_name).returncode == 1
