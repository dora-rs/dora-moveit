import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "tools" / "conformance" / "run.py"
REF = ROOT / "tools" / "conformance" / "ref_arm_package"
BAD = HERE / "fixtures" / "bad_packages"


def cli(*args):
    return subprocess.run([sys.executable, str(RUN), "check", *args], capture_output=True, text=True)


def test_cli_exit_codes(tmp_path):
    ok = cli("--package", str(REF), "--arm", "ref_arm", "--level", "0", "--workspace", str(tmp_path / "ws"))
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "level: L0" in ok.stdout
    assert "PASS static.manifest" in ok.stdout
    bad = cli("--package", str(BAD / "deprecated_core_port"), "--arm", "ref_arm", "--level", "0",
              "--workspace", str(tmp_path / "ws2"))
    assert bad.returncode == 1 and "FAIL static.ports" in bad.stdout and "level: none" in bad.stdout
    assert cli("--package", str(REF), "--level", "0", "--workspace", str(tmp_path / "w")).returncode == 2


def test_cli_report(tmp_path):
    ws = tmp_path / "ws"
    out = cli("--package", str(REF), "--arm", "ref_arm", "--level", "0", "--workspace", str(ws),
              "--set", "arrival_tolerance=0.05")
    assert out.returncode == 0, out.stdout + out.stderr
    rep = json.loads((ws / "conformance" / "ref_arm" / "report.json").read_text())
    assert rep["arm"] == "ref_arm" and rep["level"] == "L0" and rep["requested_level"] == 0
    assert rep["overrides"] == {"arrival_tolerance": 0.05}
    assert [c["id"] for c in rep["levels"]["L0"]["checks"]][0] == "static.manifest"
    assert set(rep["renders"]) >= {"ref_fake", "ref_read", "ref_sim"}
    assert rep["packages"][0]["name"] == "ref-arm-package" and "commit" in rep["packages"][0]
    assert rep["levels"]["L1"] is None
    assert rep["workspace"] == str(ws.resolve())


def test_cli_custom_work_and_report(tmp_path):
    work, extra = tmp_path / "w", tmp_path / "r" / "x.json"
    out = cli("--package", str(REF), "--arm", "ref_arm", "--workspace", str(tmp_path / "ws"), "--work", str(work),
              "--report", str(extra))
    assert out.returncode == 0 and (work / "report.json").is_file() and extra.is_file()


def test_cli_usage_errors(tmp_path):
    base = ["--package", str(REF), "--arm", "ref_arm", "--workspace", str(tmp_path / "ws")]
    for extra in (["--level", "1"], ["--level", "2"], ["--set", "bogus"], ["--set", "nope=1"],
                  ["--set", "arrival_tolerance=abc"]):
        got = cli(*base, *extra)
        assert got.returncode == 2, extra
    assert "level 1 comes in a later task" in cli(*base, "--level", "1").stderr
    assert cli("--package", str(tmp_path / "missing"), "--arm", "ref_arm", "--workspace", str(tmp_path)).returncode == 1
