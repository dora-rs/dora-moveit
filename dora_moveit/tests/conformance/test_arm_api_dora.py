"""arm_api for real: the reference arm's sim and fake adapters with the arm_command app in dora (a few minutes)."""

import json
import subprocess
import sys

import pytest

from dora_moveit.conformance.arm_api.checks import ARM_API_IDS

from .test_l2_dora import needs_dora


@pytest.mark.dora
@needs_dora
def test_reference_arm_passes_arm_api(tmp_path):
    ws = tmp_path / "ws"
    out = subprocess.run([sys.executable, "-m", "dora_moveit.conformance.cli", "arm-api", "--package",
                          "builtin:ref_arm", "--arm", "ref_arm", "--workspace", str(ws)],
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.rstrip().endswith("arm_api: PASS")
    rep = json.loads((ws / "conformance" / "ref_arm" / "arm_api" / "report.json").read_text())
    assert [c["id"] for c in rep["checks"]] == list(ARM_API_IDS)
    assert all(c["status"] == "PASS" for c in rep["checks"]), rep["checks"]
