"""Semantic comparison of two dataflows: hand-written vs rendered."""

import importlib.util
import shlex
import sys
import textwrap
from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

import pytest
import yaml

from dora_moveit.description.package import load_package
from dora_moveit.description.versions import CONTRACTS_ENV, contracts_dir
from dora_moveit.render.compare import CompareError, compare, compare_dataflows
from dora_moveit.render.render import FlowRequest, find, render_flow, request_from_preset, write_rendered

REPO = Path(__file__).resolve().parents[3]
REF_PKG_DIR = REF_ARM_PACKAGE
CLI = REPO / "tools" / "render" / "compare.py"

PLANNER_WRAPPER = textwrap.dedent("""\
    import os

    if os.environ.get("PLANNER_TYPE", "simple").lower() == "simple":
        from dora_moveit.motion_planner.planner_simple_op import main
    else:
        from dora_moveit.motion_planner.planner_ompl_with_collision_op import main

    main()
    """)


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))
    return path


def flow(path: Path, nodes) -> Path:
    return write(path, yaml.safe_dump({"nodes": nodes}))


def cli():
    spec = importlib.util.spec_from_file_location("compare_cli_under_test", CLI)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wrapper_equals_module_entry(tmp_path):
    write(tmp_path / "nodes" / "planner.py", PLANNER_WRAPPER)
    hand = flow(tmp_path / "hand" / "f.yml", [
        {"id": "planner", "path": "../nodes/planner.py", "inputs": {"plan_request": "app/plan_request"},
         "outputs": ["trajectory"]}])
    gen = flow(tmp_path / "gen" / "f.gen.yml", [
        {"id": "planner", "path": "/usr/bin/python3", "args": "-m dora_moveit.nodes.planner",
         "inputs": {"plan_request": "app/plan_request"}, "outputs": ["trajectory"]}])
    assert compare_dataflows(hand, gen) == []


def test_single_import_wrapper_equals_module_entry(tmp_path):
    write(tmp_path / "nodes" / "arm_gate.py", "from dora_moveit.safety.arm_gate import main\n\nmain()\n")
    hand = flow(tmp_path / "f.yml", [{"id": "arm_gate", "path": "nodes/arm_gate.py"}])
    gen = flow(tmp_path / "g.yml", [{"id": "arm_gate", "path": "python", "args": "-m dora_moveit.nodes.arm_gate"}])
    assert compare_dataflows(hand, gen) == []


def test_wrapper_for_other_node_is_a_difference(tmp_path):
    write(tmp_path / "nodes" / "x.py", "from dora_moveit.safety.arm_gate import main\n\nmain()\n")
    hand = flow(tmp_path / "f.yml", [{"id": "planner", "path": "nodes/x.py"}])
    gen = flow(tmp_path / "g.yml", [{"id": "planner", "path": "python", "args": "-m dora_moveit.nodes.planner"}])
    diffs = compare_dataflows(hand, gen)
    assert len(diffs) == 1 and diffs[0].startswith("planner: target: ")


def test_py_file_and_interpreter_forms_equal(tmp_path):
    write(tmp_path / "apps" / "app.py", "print('x')\n")
    hand = flow(tmp_path / "hand" / "f.yml", [{"id": "app", "path": "../apps/app.py"}])
    gen = flow(tmp_path / "gen" / "g.yml", [
        {"id": "app", "path": "/opt/venv/bin/python",
         "args": shlex.quote(str(tmp_path / "apps" / "app.py"))}])
    assert compare_dataflows(hand, gen) == []


def test_py_file_args_compared(tmp_path):
    write(tmp_path / "app.py", "")
    a = flow(tmp_path / "a.yml", [{"id": "app", "path": "app.py", "args": "--fast"}])
    b = flow(tmp_path / "b.yml", [{"id": "app", "path": "python", "args": "app.py --slow"}])
    assert compare_dataflows(a, b) == ["app: args: ['--fast'] != ['--slow']"]


def test_relative_and_absolute_paths_equal(tmp_path):
    (tmp_path / "arms").mkdir()
    (tmp_path / "arms" / "a.arm.yaml").write_text("x: 1\n")
    (tmp_path / "arms" / "copy.arm.yaml").write_text("x: 1\n")
    a = flow(tmp_path / "d" / "a.yml", [
        {"id": "arm", "path": "../nodes/b.py",
         "env": {"ROBOT_DESCRIPTION": "../arms/a.arm.yaml", "MODEL_NAME": "../build/m.xml"}}])
    b = flow(tmp_path / "e" / "b.yml", [
        {"id": "arm", "path": str(tmp_path / "nodes" / "b.py"),
         "env": {"ROBOT_DESCRIPTION": str(tmp_path / "arms" / "a.arm.yaml"),
                 "MODEL_NAME": str(tmp_path / "build" / "m.xml")}}])
    assert compare_dataflows(a, b) == []


def test_robot_description_compared_by_content(tmp_path):
    (tmp_path / "one.yaml").write_text("a: 1\nb: [1, 2]\n")
    (tmp_path / "two.yaml").write_text("# a comment\nb: [1, 2]\na: 1\n")
    (tmp_path / "three.yaml").write_text("a: 2\n")
    mk = lambda name, f: flow(tmp_path / name, [{"id": "n", "path": "n.py", "env": {"ROBOT_DESCRIPTION": f}}])
    assert compare_dataflows(mk("a.yml", "one.yaml"), mk("b.yml", "two.yaml")) == []
    diffs = compare_dataflows(mk("c.yml", "one.yaml"), mk("d.yml", "three.yaml"))
    assert len(diffs) == 1 and diffs[0].startswith("n: env.ROBOT_DESCRIPTION: ")


def test_order_and_comments_ignored(tmp_path):
    a = write(tmp_path / "a.yml", """\
        # leading comment
        nodes:
          - id: x
            path: x.py
            inputs: {a: p/q, b: r/s}
            outputs: [o1, o2]
            env: {A: "1", B: "2"}
          - id: y
            path: y.py
        """)
    b = write(tmp_path / "b.yml", """\
        nodes:
          - id: y
            path: y.py
          - id: x
            env: {B: "2", A: "1"}   # trailing
            outputs: [o2, o1]
            inputs: {b: r/s, a: p/q}
            path: x.py
        """)
    assert compare_dataflows(a, b) == []


def test_reports_env_and_input_differences(tmp_path):
    a = flow(tmp_path / "a.yml", [
        {"id": "trajectory_executor", "path": "x.py", "env": {"ARRIVAL_TOLERANCE": "0.04"}},
        {"id": "app", "path": "app.py", "inputs": {"tick": "dora/timer/millis/20"}}])
    b = flow(tmp_path / "b.yml", [
        {"id": "trajectory_executor", "path": "x.py"},
        {"id": "app", "path": "app.py"}])
    assert compare_dataflows(a, b) == [
        "trajectory_executor: env.ARRIVAL_TOLERANCE: '0.04' != (missing)",
        "app: inputs.tick: 'dora/timer/millis/20' != (missing)"]


def test_outputs_difference_reported_per_output(tmp_path):
    a = flow(tmp_path / "a.yml", [{"id": "arm", "path": "a.py", "outputs": ["s", "joint_positions"]}])
    b = flow(tmp_path / "b.yml", [{"id": "arm", "path": "a.py", "outputs": ["s"]}])
    assert compare_dataflows(a, b) == ["arm: outputs.joint_positions: 'present' != (missing)"]


def test_missing_node_reported(tmp_path):
    a = flow(tmp_path / "a.yml", [{"id": "print_state", "path": "p.py"}, {"id": "app", "path": "app.py"}])
    b = flow(tmp_path / "b.yml", [{"id": "app", "path": "app.py"}, {"id": "extra", "path": "e.py"}])
    assert compare_dataflows(a, b) == ["print_state: node only in a", "extra: node only in b"]


def pinned_flows(tmp_path, a_env, b_env, node="trajectory_executor"):
    mk = lambda name, env: flow(tmp_path / name, [{"id": node, "path": "python", "args": f"-m dora_moveit.nodes.{node}",
                                                    "env": env}])
    return mk("a.yml", a_env), mk("b.yml", b_env)


def test_pinned_defaults_not_differences_by_default(tmp_path):
    a, b = pinned_flows(tmp_path, {"ARM_CONTROLLER_MODE": "setpoint"},
                        {"ARM_CONTROLLER_MODE": "setpoint", "ARM_CONTROLLER_TIMING": "exact",
                         "EXEC_VELOCITY_SCALE": "0.5", "ARRIVAL_TOLERANCE": "0.02", "ROBOT_CONFIG_MODULE": "",
                         CONTRACTS_ENV: str(contracts_dir().resolve())})
    result = compare(a, b)
    assert result.diffs == []
    pinned = {line.split(": ")[1] for line in result.pinned_defaults}
    assert {"env.ARM_CONTROLLER_TIMING", "env.EXEC_VELOCITY_SCALE", "env.ROBOT_CONFIG_MODULE",
            f"env.{CONTRACTS_ENV}"} <= pinned


def test_pinned_value_that_is_not_the_default_is_a_difference(tmp_path):
    a, b = pinned_flows(tmp_path, {}, {"ARM_CONTROLLER_TIMING": "exact", "ARRIVAL_TOLERANCE": "0.5"})
    assert compare_dataflows(a, b) == ["trajectory_executor: env.ARRIVAL_TOLERANCE: (missing) != '0.5'"]


def test_pinned_defaults_shown_when_option_off(tmp_path):
    a, b = pinned_flows(tmp_path, {}, {"ARM_CONTROLLER_TIMING": "exact"})
    assert compare_dataflows(a, b, ignore_pinned_defaults=False) == [
        "trajectory_executor: env.ARM_CONTROLLER_TIMING: (missing) != 'exact'"]


def test_pinned_default_only_applies_to_rendered_side_and_backbone(tmp_path):
    # only on the hand-written side (a): a real difference
    a, b = pinned_flows(tmp_path, {"ARM_CONTROLLER_TIMING": "exact"}, {})
    assert compare_dataflows(a, b) == ["trajectory_executor: env.ARM_CONTROLLER_TIMING: 'exact' != (missing)"]
    # a non-backbone node: a real difference
    mk = lambda name, env: flow(tmp_path / name, [{"id": "app", "path": "app.py", "env": env}])
    assert compare_dataflows(mk("c.yml", {}), mk("d.yml", {"ARM_CONTROLLER_TIMING": "exact"})) == [
        "app: env.ARM_CONTROLLER_TIMING: (missing) != 'exact'"]


MG_OUTPUTS = ["plan_request", "ik_request", "scene_command", "stop_request", "estop_request", "release_request",
              "cartesian_trajectory"]


def test_move_group_app_config_module_is_a_pinned_default(tmp_path):
    """The renderer writes ROBOT_CONFIG_MODULE "" on an app with uses: [move_group] (its MoveGroup outputs)."""
    mk = lambda name, env, outs: flow(tmp_path / name, [{"id": "app", "path": "app.py", "outputs": outs, "env": env}])
    result = compare(mk("a.yml", {}, MG_OUTPUTS), mk("b.yml", {"ROBOT_CONFIG_MODULE": ""}, MG_OUTPUTS))
    assert result.diffs == [] and result.pinned_defaults == ["app: env.ROBOT_CONFIG_MODULE: (missing) != ''"]
    assert compare_dataflows(mk("c.yml", {}, MG_OUTPUTS), mk("d.yml", {"ROBOT_CONFIG_MODULE": ""}, MG_OUTPUTS),
                             ignore_pinned_defaults=False)
    # not empty: a difference; an app without MoveGroup's outputs: a difference
    assert compare_dataflows(mk("e.yml", {}, MG_OUTPUTS), mk("f.yml", {"ROBOT_CONFIG_MODULE": "x.y"}, MG_OUTPUTS))
    assert compare_dataflows(mk("g.yml", {}, []), mk("h.yml", {"ROBOT_CONFIG_MODULE": ""}, []))
    # another app variable is still a difference
    assert compare_dataflows(mk("i.yml", {}, MG_OUTPUTS), mk("j.yml", {"APP_X": "1"}, MG_OUTPUTS))


def test_numeric_default_compared_as_number(tmp_path):
    from dora_moveit.trajectory_execution.trajectory_executor import ExecutorConfig
    default = ExecutorConfig.from_env({}).arrival_tolerance
    a, b = pinned_flows(tmp_path, {}, {"ARRIVAL_TOLERANCE": f"{default:.6f}"})
    result = compare(a, b)
    assert result.diffs == [] and len(result.pinned_defaults) == 1


def test_planner_and_ik_defaults(tmp_path):
    a, b = pinned_flows(tmp_path, {}, {"PLANNER_TYPE": "simple"}, node="planner")
    assert compare_dataflows(a, b) == []
    a, b = pinned_flows(tmp_path, {}, {"PLANNER_TYPE": "ompl"}, node="planner")
    assert len(compare_dataflows(a, b)) == 1


def test_bad_file_raises(tmp_path):
    bad = write(tmp_path / "bad.yml", "nodes: 3\n")
    good = flow(tmp_path / "g.yml", [{"id": "a", "path": "a.py"}])
    with pytest.raises(CompareError):
        compare_dataflows(bad, good)
    with pytest.raises(CompareError):
        compare_dataflows(tmp_path / "missing.yml", good)


# ---- smoke: the reference package's renders against hand-made equivalents

def test_rendered_reference_flow_equals_hand_made(tmp_path):
    pkg = load_package(REF_PKG_DIR)
    names = sorted(pkg.flows)
    assert names
    checked = 0
    for name in names:
        r = render_flow([pkg], request_from_preset([pkg], name), tmp_path / "ws")
        gen = write_rendered(r, tmp_path / "ws")
        data = yaml.safe_load(gen.read_text())
        hand_nodes = []
        for n in data["nodes"]:
            h = dict(n)
            if h["id"] in ("arm_gate", "planning_scene", "planner", "ik_solver", "trajectory_executor"):
                # hand-written style: wrapper file, only the env a hand-written flow sets
                wrapper = write(tmp_path / "hand" / "nodes" / f"{h['id']}.py",
                                PLANNER_WRAPPER if h["id"] == "planner" else
                                f"from dora_moveit.{ {'arm_gate': 'safety.arm_gate', 'planning_scene': 'motion_planner.planning_scene_op', 'ik_solver': 'ik_solver.ik_op', 'trajectory_executor': 'trajectory_execution.trajectory_executor'}[h['id']] } import main\n\nmain()\n")
                h["path"] = "nodes/" + wrapper.name
                h.pop("args")
                keep = {"ROBOT_DESCRIPTION", "ARM_GATE_MODE", "ARM_CONTROLLER_MODE", "PLANNER_TYPE"}
                h["env"] = {k: v for k, v in h["env"].items() if k in keep}
            hand_nodes.append(h)
        hand = flow(tmp_path / "hand" / f"{name}.yml", hand_nodes)
        result = compare(hand, gen)
        assert result.diffs == [], (name, result.diffs)
        if any(n["id"] == "trajectory_executor" for n in data["nodes"]):  # full backbone
            assert result.pinned_defaults
            assert compare(hand, gen, ignore_pinned_defaults=False).diffs
        checked += 1
    assert checked == len(names)


def test_rendered_reference_flow_detects_edit(tmp_path):
    pkg = load_package(REF_PKG_DIR)
    r = render_flow([pkg], request_from_preset([pkg], sorted(pkg.flows)[0]), tmp_path / "ws")
    gen = write_rendered(r, tmp_path / "ws")
    data = yaml.safe_load(gen.read_text())
    arm = next(n for n in data["nodes"] if n["id"] == "arm")
    arm["inputs"]["tick"] = "dora/timer/millis/33"
    edited = flow(tmp_path / "edited.yml", data["nodes"])
    diffs = compare_dataflows(gen, edited)
    assert diffs and diffs[0].startswith("arm: inputs.tick: ")


# ---- command line

def test_cli_exit_codes(tmp_path, capsys):
    a = flow(tmp_path / "a.yml", [{"id": "x", "path": "x.py", "env": {"K": "1"}}])
    same = flow(tmp_path / "same.yml", [{"id": "x", "path": "x.py", "env": {"K": "1"}}])
    other = flow(tmp_path / "other.yml", [{"id": "x", "path": "x.py", "env": {"K": "2"}}])
    mod = cli()
    assert mod.main([str(a), str(same)]) == 0
    assert capsys.readouterr().out == ""
    assert mod.main([str(a), str(other)]) == 1
    assert "x: env.K: '1' != '2'" in capsys.readouterr().out
    assert mod.main([str(a), str(tmp_path / "nope.yml")]) == 2
    assert capsys.readouterr().err.strip()


def test_cli_lists_pinned_defaults_and_flag(tmp_path, capsys):
    a, b = pinned_flows(tmp_path, {}, {"ARM_CONTROLLER_TIMING": "exact"})
    mod = cli()
    assert mod.main([str(a), str(b)]) == 0
    assert "pinned default" in capsys.readouterr().out
    assert mod.main([str(a), str(b), "--no-ignore-pinned-defaults"]) == 1
