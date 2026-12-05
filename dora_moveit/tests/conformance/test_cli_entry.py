"""The ``dora-moveit-check`` entry, the probe and the L2 app as modules, and the selftest outside a checkout."""

import re
import sys
from pathlib import Path

import yaml

from dora_moveit.conformance import REF_ARM_PACKAGE, selftest
from dora_moveit.conformance.arm_l1 import run as l1_run
from dora_moveit.conformance.arm_l2 import suite

REPO = Path(__file__).resolve().parents[3]
PYPROJECT = REPO / "dora_moveit" / "pyproject.toml"
REF_ARM = REF_ARM_PACKAGE / "arms" / "ref_arm.arm.yaml"


def test_console_script_declared():
    text = PYPROJECT.read_text()
    section = re.search(r"^\[project\.scripts\]\n(.*?)(?=^\[|\Z)", text, re.S | re.M)
    assert section is not None
    assert 'dora-moveit-check = "dora_moveit.conformance.cli:main"' in section.group(1)


def test_probe_and_app_run_as_modules(tmp_path):
    flow = l1_run.write_dataflow(tmp_path, "boot", "setpoint", {"path": "adapter.py"}, REF_ARM, {})
    probe = yaml.safe_load(flow.read_text())["nodes"][0]
    assert probe["path"] == sys.executable
    assert probe["args"].startswith("-m dora_moveit.conformance.arm_l1.probe")
    rendered = suite.render_l2([REF_ARM_PACKAGE], "ref_arm", tmp_path / "ws", tmp_path)
    app = next(n for n in yaml.safe_load(rendered.text)["nodes"] if n["id"] == "app")
    assert app["path"] == sys.executable
    assert app["args"].startswith("-m dora_moveit.conformance.arm_l2.app")


def test_selftest_outside_checkout_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(selftest, "BAD", tmp_path / "missing" / "bad_packages")
    assert selftest.main(["--level", "0", "--work", str(tmp_path / "w")]) == 2
    assert "source checkout" in capsys.readouterr().err
