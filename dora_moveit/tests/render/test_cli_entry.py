"""The ``dora-moveit-render`` entry: the package main, the old script and the declared console script agree."""

import json
import re
from pathlib import Path

from dora_moveit.render import cli

REPO = Path(__file__).resolve().parents[3]
PYPROJECT = REPO / "dora_moveit" / "pyproject.toml"
FLOW = "ref_fake"  # a preset of the reference arm package


def test_reproduce_command_uses_console_script(tmp_path):
    assert cli.main(["--package", "builtin:ref_arm", "--flow", FLOW, "--workspace", str(tmp_path)]) == 0
    record = json.loads((tmp_path / "flows" / FLOW / "render.json").read_text())
    assert record["command"].startswith("dora-moveit-render ")
    assert "tools/render" not in record["command"]


def test_console_script_declared():
    text = PYPROJECT.read_text()
    section = re.search(r"^\[project\.scripts\]\n(.*?)(?=^\[|\Z)", text, re.S | re.M)
    assert section is not None
    assert 'dora-moveit-render = "dora_moveit.render.cli:main"' in section.group(1)
