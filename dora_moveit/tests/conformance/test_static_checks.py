import copy
import shutil
import subprocess
from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

import pytest
import yaml

from dora_moveit.conformance.arm_check import static_checks
from dora_moveit.conformance.arm_check.report import Check, level_of, write_report
from dora_moveit.conformance.arm_check.static_checks import check_safety_env, check_safety_wiring, run_static
from dora_moveit.description.package import load_package
from dora_moveit.render.render import render_flow, request_from_preset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REF = REF_ARM_PACKAGE
BAD = HERE / "fixtures" / "bad_packages"

BAD_CASES = [
    ("newer_requires", "static.manifest"),
    ("missing_adapter_path", "static.adapters"),
    ("sim_model_missing", "static.adapters"),
    ("fragment_to_setpoint", "static.render"),
    ("fragment_gate_id", "static.render"),
    ("app_wired_to_arm_commands", "static.render"),
    ("adapter_reads_planner", "static.render"),
    ("read_adapter_unpinned", "static.safety_env"),
    ("deprecated_core_port", "static.ports"),
    ("read_flow_unpinned_enable", "static.safety_env"),
]
IDS = ["static.manifest", "static.description", "static.adapters", "static.apps", "static.render",
       "static.safety_wiring", "static.ports", "static.safety_env", "static.core_untouched"]


def run(path, tmp_path, core_root=ROOT):
    return run_static([path], "ref_arm", tmp_path / "ws", core_root)


def by_id(checks):
    return {c.id: c for c in checks}


def test_reference_package_passes_l0(tmp_path):
    checks = run(REF, tmp_path)
    assert [c.id for c in checks] == IDS
    assert all(c.status == "PASS" for c in checks), [(c.id, c.status, c.detail) for c in checks]
    assert level_of({0: checks}) == "L0"


@pytest.mark.parametrize("bad,check", BAD_CASES)
def test_bad_package_caught_by_target_check(bad, check, tmp_path):
    checks = run(BAD / bad, tmp_path)
    got = by_id(checks)
    assert got[check].status == "FAIL", [(c.id, c.status, c.detail) for c in checks]
    assert level_of({0: checks}) == "none"


def test_bad_detail_names_the_problem(tmp_path):
    assert "model_build" in by_id(run(BAD / "sim_model_missing", tmp_path))["static.adapters"].detail
    assert "joint_commands" in by_id(run(BAD / "deprecated_core_port", tmp_path))["static.ports"].detail
    assert "REF_ENABLE" in by_id(run(BAD / "read_flow_unpinned_enable", tmp_path))["static.safety_env"].detail
    assert "arm_gate" in by_id(run(BAD / "fragment_gate_id", tmp_path))["static.render"].detail
    detail = by_id(run(BAD / "adapter_reads_planner", tmp_path))["static.render"].detail
    assert "ref_fake" in detail and "trajectory" in detail and "planner/trajectory" in detail
    detail = by_id(run(BAD / "read_adapter_unpinned", tmp_path))["static.safety_env"].detail
    assert "ref_read" in detail and "a read adapter must pin its enable variable" in detail


def test_unknown_arm_fails_description(tmp_path):
    checks = run_static([REF], "nope", tmp_path / "ws", ROOT)
    assert by_id(checks)["static.description"].status == "FAIL"


# ---- the wiring check on hand-edited dataflows (the renderer refuses most of these before they exist)


def rendered(flow, tmp_path):
    pkg = load_package(REF)
    r = render_flow([pkg], request_from_preset([pkg], flow), tmp_path / "ws")
    return copy.deepcopy(r.dataflow)


def node(df, nid):
    return next(n for n in df["nodes"] if n["id"] == nid)


def test_wiring_passes_rendered_flows(tmp_path):
    for flow in ("ref_fake", "ref_read", "ref_sim"):
        assert check_safety_wiring(rendered(flow, tmp_path)) == []


def test_wiring_arm_command_from_app(tmp_path):
    df = rendered("ref_fake", tmp_path)
    node(df, "arm")["inputs"]["stop"] = "app/stop_request"
    assert any("arm" in p and "stop" in p for p in check_safety_wiring(df))


def test_wiring_fragment_feeds_backbone(tmp_path):
    df = rendered("ref_fake", tmp_path)
    df["nodes"].append({"id": "cam", "path": "dynamic", "outputs": ["image"]})
    node(df, "planner")["inputs"]["scene_update"] = "cam/image"
    assert any("planner" in p and "cam" in p for p in check_safety_wiring(df))


def test_wiring_fragment_feeds_arm_command_input(tmp_path):
    df = rendered("ref_fake", tmp_path)
    df["nodes"].append({"id": "cam", "path": "dynamic", "outputs": ["go"]})
    node(df, "arm")["inputs"]["joint_setpoint"] = "cam/go"
    assert check_safety_wiring(df)


@pytest.mark.parametrize("src", ["planner/trajectory", "app/plan_request", "trajectory_executor/execution_status",
                                 "ik_solver/ik_solution", "planning_scene/scene_update"])
def test_wiring_arm_reads_a_core_node_other_than_the_gate(tmp_path, src):
    """Any arm input from a backbone node other than arm_gate fails, command port name or not."""
    df = rendered("ref_fake", tmp_path)
    node(df, "arm")["inputs"]["extra"] = src
    problems = check_safety_wiring(df)
    assert any("arm input 'extra'" in p and src in p for p in problems), problems


def test_wiring_arm_may_read_gate_timers_and_fragments(tmp_path):
    df = rendered("ref_fake", tmp_path)
    df["nodes"].append({"id": "cam", "path": "dynamic", "outputs": ["img"]})
    node(df, "arm")["inputs"].update(gate="arm_gate/gate_status", slow="dora/timer/millis/500", img="cam/img")
    assert check_safety_wiring(df) == []


def test_wiring_check_is_the_renderers():
    """L0 and the renderer run the same function (the renderer refuses what L0 would fail)."""
    from dora_moveit.render import wiring
    assert check_safety_wiring is wiring.check_safety_wiring


def test_wiring_reads_executor_setpoint(tmp_path):
    df = rendered("ref_fake", tmp_path)
    node(df, "app")["inputs"]["spy"] = "trajectory_executor/setpoint_out"
    assert any("setpoint_out" in p for p in check_safety_wiring(df))


def test_wiring_read_flow_has_no_command_ports(tmp_path):
    df = rendered("ref_read", tmp_path)
    node(df, "arm")["inputs"]["stop"] = "app/stop_request"
    assert check_safety_wiring(df)


# ---- the env check


def test_safety_env_pinned_written(tmp_path):
    df = rendered("ref_read", tmp_path)
    assert check_safety_env(df, ["REF_ENABLE"]) == []
    node(df, "arm")["env"].pop("REF_ENABLE")
    assert check_safety_env(df, ["REF_ENABLE"])
    node(df, "arm")["env"]["REF_ENABLE"] = ""
    assert check_safety_env(df, ["REF_ENABLE"])


def copy_ref(tmp_path, edit):
    root = tmp_path / "pkg"
    shutil.copytree(REF, root, ignore=shutil.ignore_patterns("__pycache__"))
    man = root / "dora_moveit_package.yaml"
    data = yaml.safe_load(man.read_text())
    edit(data["provides"])
    man.write_text(yaml.safe_dump(data, sort_keys=False))
    return root


def test_real_adapter_without_pinned_passes_with_a_note(tmp_path):
    def edit(p):
        p["adapters"]["ref_real"] = {"arm": "ref_arm", "kind": "real", "mode": "setpoint",
                                     "module": "dora_moveit.controller.reference_setpoint",
                                     "inputs": {"tick": "dora/timer/millis/20"}}
        p["flows"]["ref_real"] = {"adapter": "ref_real", "app": "print_state"}
    got = by_id(run(copy_ref(tmp_path, edit), tmp_path))["static.safety_env"]
    assert got.status == "PASS", got.detail
    assert "note:" in got.detail and "ref_real" in got.detail and "pins no variable" in got.detail


def test_read_adapter_without_pinned_fails_even_without_a_preset(tmp_path):
    def edit(p):
        p["adapters"]["ref_read"].pop("pinned")
        p["flows"].pop("ref_read")
    got = by_id(run(copy_ref(tmp_path, edit), tmp_path))["static.safety_env"]
    assert got.status == "FAIL" and "ref_read" in got.detail


def test_no_flow_rendered_fails_render_naming_why(tmp_path):
    def edit(p):
        p["apps"] = {}
        p["flows"] = {}
    checks = run(copy_ref(tmp_path, edit), tmp_path)
    got = by_id(checks)["static.render"]
    assert got.status == "FAIL" and "no flow could be rendered" in got.detail and "no app" in got.detail
    assert level_of({0: checks}) == "none"


# ---- the core is not written


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_core_untouched_detects_new_file(tmp_path, monkeypatch):
    core = tmp_path / "core"
    core.mkdir()
    git(core, "init", "-q")
    (core / "a.txt").write_text("a")
    real = static_checks.render_flow

    def writing_render(*args, **kwargs):
        (core / "stray.gen.yml").write_text("generated into the core")
        return real(*args, **kwargs)

    monkeypatch.setattr(static_checks, "render_flow", writing_render)
    got = by_id(run(REF, tmp_path, core_root=core))["static.core_untouched"]
    assert got.status == "FAIL" and "stray.gen.yml" in got.detail


def test_core_untouched_passes_clean_git_and_non_git(tmp_path):
    core = tmp_path / "core"
    core.mkdir()
    (core / "a.txt").write_text("a")
    assert by_id(run(REF, tmp_path, core_root=core))["static.core_untouched"].status == "PASS"  # not git
    git(core, "init", "-q")
    assert by_id(run(REF, tmp_path, core_root=core))["static.core_untouched"].status == "PASS"


def test_core_untouched_mtime_fallback_detects_change(tmp_path, monkeypatch):
    core = tmp_path / "core"
    core.mkdir()
    (core / "a.txt").write_text("a")
    real = static_checks.render_flow

    def writing_render(*args, **kwargs):
        (core / "new.txt").write_text("x")
        return real(*args, **kwargs)

    monkeypatch.setattr(static_checks, "render_flow", writing_render)
    assert by_id(run(REF, tmp_path, core_root=core))["static.core_untouched"].status == "FAIL"


# ---- level_of and the report


def test_level_of():
    P, F, S = Check("x", "PASS", ""), Check("y", "FAIL", ""), Check("z", "SKIP", "")
    assert level_of({0: [P]}) == "L0"
    assert level_of({0: [P], 1: [P]}) == "L1"
    assert level_of({0: [P], 1: [P], 2: [P]}) == "L2"
    assert level_of({0: [P], 1: [P, S]}) == "L0"
    assert level_of({0: [P, F]}) == "none"
    assert level_of({0: [P, S]}) == "none"
    assert level_of({0: [P], 1: [F], 2: [P]}) == "L0"
    assert level_of({}) == "none"


def test_write_report(tmp_path):
    path = write_report(tmp_path / "w", {"a": 1})
    assert path == tmp_path / "w" / "report.json" and path.is_file()
