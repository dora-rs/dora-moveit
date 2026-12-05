"""The scripts under tools/ forward to the package, whatever the caller's directory."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from dora_moveit.conformance import REF_ARM_PACKAGE

REPO = Path(__file__).resolve().parents[2]
SHIMS = [
    "tools/render/render.py",
    "tools/render/compare.py",
    "tools/description/from_config.py",
    "tools/description/to_mjcf.py",
    "tools/conformance/run.py",
    "tools/conformance/selftest.py",
    "tools/conformance/arm_l1/run.py",
    "tools/conformance/arm_l1/selftest.py",
]


def _run(script, args, cwd):
    return subprocess.run([sys.executable, str(REPO / script)] + list(args), cwd=cwd, capture_output=True, text=True)


@pytest.mark.parametrize("script", SHIMS)
def test_shims_forward_from_foreign_cwd(script, tmp_path):
    done = _run(script, ["--help"], tmp_path)
    assert done.returncode == 0, done.stderr
    assert "usage:" in done.stdout


def test_render_shim_resolves_relative_package_against_cwd(tmp_path):
    shutil.copytree(REF_ARM_PACKAGE, tmp_path / "pkg")
    done = _run("tools/render/render.py", ["--package", "pkg", "--list"], tmp_path)
    assert done.returncode == 0, done.stderr
    assert "ref_fake" in done.stdout


def test_render_shim_exit_code_matches_package_main(tmp_path):
    from dora_moveit.render import cli

    bad = ["--package", "builtin:no_such_arm", "--list"]
    assert cli.main(bad) == 2
    assert _run("tools/render/render.py", bad, tmp_path).returncode == 2
    assert _run("tools/render/render.py", ["--bogus"], tmp_path).returncode == 2


def test_render_shim_output_matches_package_main(tmp_path):
    from dora_moveit.render import cli

    args = ["--package", "builtin:ref_arm", "--flow", "ref_fake", "--workspace"]
    ws_pkg, ws_old = tmp_path / "pkg", tmp_path / "old"
    assert cli.main(args + [str(ws_pkg)]) == 0
    done = _run("tools/render/render.py", args + [str(ws_old)], tmp_path)
    assert done.returncode == 0, done.stderr

    def body(ws):  # without the render id line; the workspace differs, so mask it
        gen = (ws / "flows" / "ref_fake" / "ref_fake.gen.yml").read_text()
        return gen.split("\n", 1)[1].replace(str(ws.resolve()), "WS")

    assert body(ws_pkg) == body(ws_old)


@pytest.mark.parametrize("script,module", [
    ("tools/render/compare.py", "dora_moveit.render.compare_cli"),
    ("tools/description/from_config.py", "dora_moveit.description.tools.from_config"),
    ("tools/description/to_mjcf.py", "dora_moveit.description.tools.to_mjcf"),
])
def test_shim_bad_argument_exit_code_matches_package_main(script, module, tmp_path):
    import importlib

    with pytest.raises(SystemExit) as exc:
        importlib.import_module(module).main(["--bogus"])
    assert exc.value.code == 2
    assert _run(script, ["--bogus"], tmp_path).returncode == 2


def test_conformance_shim_resolves_relative_package_against_cwd(tmp_path):
    shutil.copytree(REF_ARM_PACKAGE, tmp_path / "pkg")
    done = _run("tools/conformance/run.py", ["check", "--package", "pkg", "--arm", "ref_arm", "--level", "0",
                                              "--workspace", "ws"], tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "level: L0" in done.stdout
    assert (tmp_path / "ws" / "conformance" / "ref_arm" / "report.json").is_file()


def test_check_cli_matches_shim(tmp_path):
    from dora_moveit.conformance import cli

    def level(out):
        return next(line for line in out.splitlines() if line.startswith("level:"))

    args = ["check", "--arm", "ref_arm", "--level", "0", "--workspace"]
    done_pkg = subprocess.run([sys.executable, "-m", "dora_moveit.conformance.cli", "check", "--package",
                               "builtin:ref_arm"] + args[1:] + [str(tmp_path / "pkg")], cwd=tmp_path,
                              capture_output=True, text=True)
    assert cli.main(["check", "--package", "builtin:ref_arm"] + args[1:] + [str(tmp_path / "in")]) == 0
    done_old = _run("tools/conformance/run.py", args[:1] + ["--package", str(REF_ARM_PACKAGE)] + args[1:]
                    + [str(tmp_path / "old")], tmp_path)
    assert done_pkg.returncode == done_old.returncode == 0, done_old.stdout + done_old.stderr
    assert level(done_pkg.stdout) == level(done_old.stdout) == "level: L0"


def test_conformance_shim_bad_argument_exit_code_matches_package_main(tmp_path):
    from dora_moveit.conformance import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(["--bogus"])
    assert exc.value.code == 2
    assert _run("tools/conformance/run.py", ["--bogus"], tmp_path).returncode == 2
    bad = ["check", "--package", "builtin:no_such_arm", "--arm", "ref_arm", "--workspace", str(tmp_path / "ws")]
    assert cli.main(bad) == 2
    assert _run("tools/conformance/run.py", bad, tmp_path).returncode == 2


@pytest.mark.parametrize("script,module", [
    ("tools/conformance/selftest.py", "dora_moveit.conformance.selftest"),
    ("tools/conformance/arm_l1/run.py", "dora_moveit.conformance.arm_l1.run"),
    ("tools/conformance/arm_l1/selftest.py", "dora_moveit.conformance.arm_l1.selftest"),
])
def test_other_conformance_shims_bad_argument_exit_code_matches_package_main(script, module, tmp_path):
    import importlib

    with pytest.raises(SystemExit) as exc:
        importlib.import_module(module).main(["--bogus"])
    assert exc.value.code == 2
    assert _run(script, ["--bogus"], tmp_path).returncode == 2
