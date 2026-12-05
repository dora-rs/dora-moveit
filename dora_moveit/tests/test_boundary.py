"""The core names no arm model and depends on no vendor SDK."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

FORBIDDEN = (
    "gen72", "gen_72", "ur5e", "lm3", "lebai", "so101", "so-101", "rebot",
    "b601", "lekiwi", "hunter", "nano_pick", "realman", "rm_robot_interface",
    "robotic_arm", "lebai_sdk", "robstride", "motorbridge",
)
VENDOR_SDKS = ("lebai", "realman", "robotic_arm", "robstride", "motorbridge")

WHOLE_FILE_EXEMPT = {
    "RELEASE.md",
    "contracts/CHANGELOG.md",
    "dora_moveit/tests/test_boundary.py",
}
README_BEGIN = "<!-- arm-packages:begin -->"
README_END = "<!-- arm-packages:end -->"


def _tracked_files():
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
        ).stdout
    except (subprocess.CalledProcessError, OSError):
        pytest.skip("not a git checkout")
    return [p for p in out.decode("utf-8", "replace").split("\0") if p]


def test_no_arm_names_in_the_core():
    hits = []
    for rel in _tracked_files():
        if rel in WHOLE_FILE_EXEMPT:
            continue
        path = ROOT / rel
        if not path.is_file():
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue
        in_block = False
        for no, line in enumerate(text.splitlines(), 1):
            if rel == "README.md":
                if README_BEGIN in line:
                    in_block = True
                    continue
                if README_END in line:
                    in_block = False
                    continue
                if in_block:
                    continue
            low = line.lower()
            for word in FORBIDDEN:
                if word in low:
                    hits.append(f"{rel}:{no}:{word}")
    assert not hits, "arm or vendor names in the core:\n" + "\n".join(hits)


def test_no_vendor_sdk_dependency():
    try:
        import tomllib
    except ModuleNotFoundError:
        try:
            import tomli as tomllib
        except ModuleNotFoundError:
            pytest.skip("no TOML parser: needs Python 3.11+ or the tomli package")
    for rel in ("dora_moveit/pyproject.toml", "dora-mujoco/pyproject.toml"):
        data = tomllib.loads((ROOT / rel).read_text(encoding="utf-8"))
        project = data.get("project", {})
        deps = list(project.get("dependencies", []))
        for extra in project.get("optional-dependencies", {}).values():
            deps.extend(extra)
        for dep in deps:
            for sdk in VENDOR_SDKS:
                assert sdk not in dep.lower(), f"{rel} depends on {dep}"
