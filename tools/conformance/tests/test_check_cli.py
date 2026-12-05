import json
import shutil
import subprocess
import sys
from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "tools" / "conformance" / "run.py"
REF = REF_ARM_PACKAGE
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
    for extra in (["--level", "3"], ["--set", "bogus"], ["--set", "nope=1"], ["--set", "arrival_tolerance=abc"],
                  ["--set", "arrival_tolerance=-1"], ["--set", "arrival_tolerance=nan"]):
        got = cli(*base, *extra)
        assert got.returncode == 2, extra
    assert cli("--package", str(tmp_path / "missing"), "--arm", "ref_arm", "--workspace", str(tmp_path)).returncode == 1


def test_level_1_skips_without_a_fake_adapter(tmp_path):
    root = tmp_path / "pkg"
    shutil.copytree(REF, root, ignore=shutil.ignore_patterns("__pycache__"))
    manifest = root / "dora_moveit_package.yaml"
    data = yaml.safe_load(manifest.read_text())
    del data["provides"]["adapters"]["ref_fake"]
    del data["provides"]["flows"]["ref_fake"]
    manifest.write_text(yaml.safe_dump(data, sort_keys=False))
    ws = tmp_path / "ws"
    out = cli("--package", str(root), "--arm", "ref_arm", "--level", "1", "--workspace", str(ws))
    assert out.returncode == 1, out.stdout + out.stderr
    assert "SKIP L1 arm 'ref_arm' declares no fake adapter" in out.stdout
    rep = json.loads((ws / "conformance" / "ref_arm" / "report.json").read_text())
    assert rep["levels"]["L1"]["checks"][0]["status"] == "SKIP" and rep["levels"]["L2"] is None
    assert not (ws / "conformance" / "ref_arm" / "L1").exists()
