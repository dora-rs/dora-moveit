"""The core names no arm model and depends on no vendor SDK."""

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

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
    import pytest
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
        ).stdout
    except (subprocess.CalledProcessError, OSError):
        pytest.skip("not a git checkout")
    return [p for p in out.decode("utf-8", "replace").split("\0") if p]


def scan_text(label, text, hits, readme_blocks=False):
    """Append `label:line:word` for every forbidden word in `text`."""
    in_block = False
    for no, line in enumerate(text.splitlines(), 1):
        if readme_blocks:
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
                hits.append(f"{label}:{no}:{word}")


def scan_name(label, hits):
    low = label.lower()
    for word in FORBIDDEN:
        if word in low:
            hits.append(f"{label}:name:{word}")


def scan_wheels(wheels):
    """Scan file names and decodable text inside wheels; return the hits."""
    hits = []
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as zf:
            for info in zf.infolist():
                label = f"{Path(wheel).name}!{info.filename}"
                scan_name(label, hits)
                if info.is_dir():
                    continue
                try:
                    text = zf.read(info).decode("utf-8")
                except UnicodeDecodeError:
                    continue
                scan_text(label, text, hits)
    return hits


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
        scan_text(rel, text, hits, readme_blocks=(rel == "README.md"))
    assert not hits, "arm or vendor names in the core:\n" + "\n".join(hits)


def test_no_vendor_sdk_dependency():
    import pytest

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


def main(argv):
    if len(argv) < 2 or argv[0] != "--wheel":
        print("usage: test_boundary.py --wheel <whl>...", file=sys.stderr)
        return 2
    hits = scan_wheels(argv[1:])
    if hits:
        print("arm or vendor names in the wheels:")
        print("\n".join(hits))
        return 1
    print(f"clean: {len(argv) - 1} wheel(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
