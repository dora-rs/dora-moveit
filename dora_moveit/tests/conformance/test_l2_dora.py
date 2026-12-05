"""L2 for real: dora dataflows with dora-mujoco and the bad sim stand-ins (about a minute each)."""

import json
import subprocess
import sys
from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

import pytest

from dora_moveit.conformance import selftest
from dora_moveit.conformance.arm_l1.run import dora_env, find_dora

HERE = Path(__file__).resolve().parent
RUN = ["-m", "dora_moveit.conformance.cli"]
REF = REF_ARM_PACKAGE


def _dora_1_1() -> bool:
    env = dora_env()
    dora = find_dora(env)
    if dora is None:
        return False
    try:
        out = subprocess.run([dora, "--version"], capture_output=True, text=True, env=env, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    parts = out.split()
    return len(parts) >= 2 and parts[-1].startswith("1.1.")


needs_dora = pytest.mark.skipif(not _dora_1_1(), reason="needs dora 1.1.x")


@pytest.mark.dora
@needs_dora
def test_reference_package_reaches_l2(tmp_path):
    ws = tmp_path / "ws"
    out = subprocess.run([sys.executable, *RUN, "check", "--package", str(REF), "--arm", "ref_arm", "--level", "2",
                          "--workspace", str(ws)], capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.rstrip().endswith("level: L2")
    rep = json.loads((ws / "conformance" / "ref_arm" / "report.json").read_text())
    assert rep["level"] == "L2" and rep["levels"]["L1"]["failed"] is False
    assert rep["levels"]["L1"]["package_adapter"] == "ref_fake"
    l2 = rep["levels"]["L2"]
    assert [c["id"] for c in l2["checks"]] == ["L2.boot_still", "L2.reach", "L2.stop", "L2.estop", "L2.release",
                                               "L2.shutdown"]
    assert all(c["status"] == "PASS" for c in l2["checks"]), l2["checks"]
    assert l2["adapter"] == "ref_sim" and l2["sim_override"] is None
    assert rep["renders"]["l2_ref_arm"] == l2["render_id"]
    assert (ws / "flows" / "l2_ref_arm" / "l2_ref_arm.gen.yml").read_text().startswith("# render id: ")


@pytest.mark.dora
@needs_dora
@pytest.mark.parametrize("stand_in,check", [("sim_frozen", "L2.reach"), ("sim_no_stop_confirm", "L2.stop")])
def test_bad_sim_caught(stand_in, check, tmp_path):
    case = next(c for c in selftest.CASES if c.name == stand_in)
    assert case.must_fail == check
    row = selftest.run_case(case, tmp_path)
    assert row["ok"], row
    assert next(c for c in row["checks"] if c["id"] == check)["status"] == "FAIL"
