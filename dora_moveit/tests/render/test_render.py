"""The dataflow renderer: core backbone behind the gate, env written out, render id, atomic write, CLI."""

import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path
from dora_moveit.conformance import REF_ARM_PACKAGE

import pytest
import yaml

from dora_moveit.controller.messages import DEFAULTS
from dora_moveit.description.package import MANIFEST_FILE, load_package
from dora_moveit.description.versions import contracts_dir
from dora_moveit.render.merge import CONTRACT_COMMAND_PORTS
from dora_moveit.render.render import (
    FlowRequest,
    RenderError,
    find,
    render_flow,
    request_from_preset,
    write_rendered,
)

REPO = Path(__file__).resolve().parents[3]
REF_PKG_DIR = REF_ARM_PACKAGE
PKG_1_0 = REPO / "dora_moveit" / "tests" / "description" / "fixtures" / "pkg_ok"

MOVES = {"path": "apps/moves.py", "uses": ["move_group"],
         "vars": {"APP_SCALE": {"default": "1.0"}, "APP_PROBE": {"default": "0", "values": ["0", "1"]}}}


def cli():
    from dora_moveit.render import cli as mod

    return mod


def nodes_of(r):
    return {n["id"]: n for n in r.dataflow["nodes"]}


@pytest.fixture
def ref_pkg():
    return load_package(REF_PKG_DIR)


def copy_pkg(tmp_path, edit=None, name="pkg", files=()):
    """The reference package copied to tmp_path/<name>, its manifest changed by ``edit(data)``."""
    root = tmp_path / name
    shutil.copytree(REF_PKG_DIR, root, ignore=shutil.ignore_patterns("__pycache__"))
    (root / "apps" / "moves.py").write_text("")
    for rel, text in files:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    p = root / MANIFEST_FILE
    data = yaml.safe_load(p.read_text())
    data["provides"]["apps"]["moves"] = json.loads(json.dumps(MOVES))
    data["provides"]["flows"]["ref_moves"] = {"adapter": "ref_fake", "app": "moves"}
    if edit:
        edit(data)
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return load_package(root)


# ------------------------------------------------------------------------------------------------ backbone


def test_backbone_wiring_matches_contract(ref_pkg, tmp_path):
    r = render_flow([ref_pkg], request_from_preset([ref_pkg], "ref_fake"), tmp_path)
    nodes = nodes_of(r)
    assert nodes["arm"]["inputs"]["joint_setpoint"] == "arm_gate/joint_setpoint"
    assert nodes["arm_gate"]["inputs"]["setpoint_in"] == "trajectory_executor/setpoint_out"
    assert nodes["planner"]["args"] == "-m dora_moveit.nodes.planner" and \
        nodes["planner"]["env"]["PLANNER_TYPE"] == "simple"
    assert all(Path(n["env"]["ROBOT_DESCRIPTION"]).is_absolute() for n in nodes.values()
               if "ROBOT_DESCRIPTION" in n.get("env", {}))


def test_move_group_app_sends_cartesian_trajectory(tmp_path):
    """MoveGroup.compute_cartesian_path()/execute() send cartesian_trajectory; the executor must receive it."""
    pkg = copy_pkg(tmp_path)
    nodes = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws"))
    assert "cartesian_trajectory" in nodes["app"]["outputs"]
    assert nodes["trajectory_executor"]["inputs"]["cartesian_trajectory"] == "app/cartesian_trajectory"


def test_plain_app_has_no_cartesian_input(ref_pkg, tmp_path):
    r = render_flow([ref_pkg], FlowRequest(adapter="ref_fake", app="print_state"), tmp_path)
    nodes = nodes_of(r)
    assert "cartesian_trajectory" not in nodes["trajectory_executor"]["inputs"]
    assert "cartesian_trajectory" not in nodes["app"].get("outputs", [])


def no_gripper(d):
    d["provides"]["adapters"]["ref_fake"].pop("end_effector", None)
    d["provides"]["adapters"]["ref_fake"].pop("env", None)


def test_setpoint_flow_with_move_group_matches_reference_wiring(tmp_path):
    """Every node's inputs and outputs as in the hand-written reference flow (setpoint mode, MoveGroup app)."""
    pkg = copy_pkg(tmp_path, no_gripper)
    r = render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws")
    nodes = nodes_of(r)
    assert list(nodes) == ["arm", "arm_gate", "planning_scene", "planner", "ik_solver", "trajectory_executor", "app"]
    wiring = {nid: (n.get("inputs", {}), n.get("outputs", [])) for nid, n in nodes.items()}
    assert wiring == {
        "arm": ({"tick": "dora/timer/millis/20", "joint_setpoint": "arm_gate/joint_setpoint", "stop": "arm_gate/stop",
                 "estop": "arm_gate/estop", "release": "arm_gate/release"},
                ["arm_joint_state", "arm_status"]),
        "arm_gate": ({"setpoint_in": "trajectory_executor/setpoint_out", "stop_request": "app/stop_request",
                      "estop_request": "app/estop_request", "release_request": "app/release_request",
                      "arm_status": "arm/arm_status", "tick": "dora/timer/millis/50"},
                     ["joint_setpoint", "stop", "estop", "release", "halt", "gate_status"]),
        "planning_scene": ({"robot_state": "arm/arm_joint_state", "scene_command": "app/scene_command",
                            "tick": "dora/timer/millis/1000"},
                           ["scene_update", "command_result"]),
        "planner": ({"plan_request": "app/plan_request", "scene_update": "planning_scene/scene_update"},
                    ["trajectory", "plan_status"]),
        "ik_solver": ({"joint_state": "arm/arm_joint_state", "ik_request": "app/ik_request"},
                      ["ik_solution", "ik_status"]),
        "trajectory_executor": ({"trajectory": "planner/trajectory", "arm_joint_state": "arm/arm_joint_state",
                                 "arm_status": "arm/arm_status", "halt": "arm_gate/halt",
                                 "cartesian_trajectory": "app/cartesian_trajectory",
                                 "tick": "dora/timer/millis/20"},
                                ["setpoint_out", "execution_status"]),
        "app": ({"arm_joint_state": {"source": "arm/arm_joint_state", "queue_size": 100},
                 "gate_status": "arm_gate/gate_status",
                 "plan_status": "planner/plan_status", "trajectory": "planner/trajectory",
                 "execution_status": "trajectory_executor/execution_status", "ik_solution": "ik_solver/ik_solution",
                 "ik_status": "ik_solver/ik_status", "command_result": "planning_scene/command_result"},
                ["plan_request", "ik_request", "scene_command", "stop_request", "estop_request", "release_request",
                 "cartesian_trajectory"]),
    }
    desc = str(pkg.provides_arms["ref_arm"])
    assert all(n["env"]["ROBOT_DESCRIPTION"] == desc for n in nodes.values())
    assert nodes["arm_gate"]["env"]["ARM_GATE_MODE"] == "local"
    assert nodes["trajectory_executor"]["env"]["ARM_CONTROLLER_MODE"] == "setpoint"
    assert nodes["arm"]["path"] == r.record["python"] and nodes["arm"]["args"] == \
        "-m dora_moveit.controller.reference_setpoint"
    for nid in ("arm_gate", "planning_scene", "planner", "ik_solver", "trajectory_executor"):
        assert nodes[nid]["path"] == r.record["python"] and nodes[nid]["args"] == f"-m dora_moveit.nodes.{nid}"
    assert nodes["app"]["path"] == r.record["python"] and nodes["app"]["args"] == str(pkg.root / "apps" / "moves.py")


def test_trajectory_mode_wiring(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"].update(mode="trajectory"))
    nodes = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws"))
    assert nodes["trajectory_executor"]["outputs"] == ["trajectory_out", "execution_status"]
    assert nodes["trajectory_executor"]["env"]["ARM_CONTROLLER_MODE"] == "trajectory"
    assert nodes["arm_gate"]["inputs"]["trajectory_in"] == "trajectory_executor/trajectory_out"
    assert "setpoint_in" not in nodes["arm_gate"]["inputs"]
    assert nodes["arm_gate"]["outputs"] == ["joint_trajectory", "stop", "estop", "release", "halt", "gate_status",
                                                  "end_effector"]
    assert nodes["arm"]["inputs"]["joint_trajectory"] == "arm_gate/joint_trajectory"
    assert "joint_setpoint" not in nodes["arm"]["inputs"]


def test_planner_from_request(ref_pkg, tmp_path):
    r = render_flow([ref_pkg], FlowRequest(adapter="ref_fake", app="print_state", planner="ompl"), tmp_path)
    assert nodes_of(r)["planner"]["env"]["PLANNER_TYPE"] == "ompl"
    with pytest.raises(RenderError, match="planner"):
        render_flow([ref_pkg], FlowRequest(adapter="ref_fake", app="print_state", planner="rrt"), tmp_path)


def test_app_without_uses_reads_only_the_arm(ref_pkg, tmp_path):
    nodes = nodes_of(render_flow([ref_pkg], request_from_preset([ref_pkg], "ref_fake"), tmp_path))
    assert nodes["app"]["inputs"] == {"arm_joint_state": {"source": "arm/arm_joint_state", "queue_size": 100},
                                      "arm_status": {"source": "arm/arm_status", "queue_size": 100}}
    assert not nodes["app"].get("outputs")
    # nothing in the flow reads an app output that does not exist
    assert not [(nid, k) for nid, n in nodes.items() for k, v in n.get("inputs", {}).items()
                if str(v["source"] if isinstance(v, dict) else v).startswith("app/")]


# ------------------------------------------------------------------------------------------------ env


def test_tolerances_become_executor_env(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"].update(
        tolerances={"arrival_tolerance": 0.04}))
    env = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws"))[
        "trajectory_executor"]["env"]
    assert env["ARRIVAL_TOLERANCE"] == "0.04"
    env = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws",
                               extra_tolerances={"arrival_tolerance": 0.05, "setpoint_expiry_s": 0.2}))[
        "trajectory_executor"]["env"]
    assert env["ARRIVAL_TOLERANCE"] == "0.05" and env["SETPOINT_EXPIRY_S"] == "0.2"


SHELL_NOISE = {  # what a shell running dora might export; none of it may reach a core node
    "ARRIVAL_TOLERANCE": "9", "ARRIVAL_TIMEOUT_S": "99", "SETPOINT_EXPIRY_S": "0.9", "START_LIMIT_TOLERANCE": "3",
    "EXEC_VELOCITY_SCALE": "0.01", "EXEC_ACCEL_SCALE": "0.01", "ARM_CONTROLLER_TIMING": "controller",
    "ARM_CONTROLLER_MODE": "trajectory", "IK_SOLVER_TYPE": "de", "ROBOT_CONFIG_MODULE": "some.robot.config",
    "PLANNER_TYPE": "ompl", "ARM_GATE_MODE": "external", "ROBOT_DESCRIPTION": "/elsewhere.arm.yaml",
}


def test_core_env_is_pinned_against_the_shell(monkeypatch, tmp_path):
    for k, v in SHELL_NOISE.items():
        monkeypatch.setenv(k, v)
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"].update(
        tolerances={"arrival_tolerance": 0.04}))
    nodes = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws"))
    base = {"ROBOT_DESCRIPTION": str(pkg.provides_arms["ref_arm"]),
            "DORA_MOVEIT_CONTRACTS": str(contracts_dir().resolve())}
    assert nodes["arm_gate"]["env"] == {**base, "ARM_GATE_MODE": "local"}
    assert nodes["planning_scene"]["env"] == {**base, "ROBOT_CONFIG_MODULE": ""}
    assert nodes["planner"]["env"] == {**base, "PLANNER_TYPE": "simple", "ROBOT_CONFIG_MODULE": ""}
    assert nodes["ik_solver"]["env"] == {**base, "IK_SOLVER_TYPE": "dls", "ROBOT_CONFIG_MODULE": ""}
    assert nodes["trajectory_executor"]["env"] == {
        **base, "ROBOT_CONFIG_MODULE": "", "ARM_CONTROLLER_MODE": "setpoint", "ARM_CONTROLLER_TIMING": "exact",
        "EXEC_VELOCITY_SCALE": "0.5", "EXEC_ACCEL_SCALE": "0.5",
        "ARRIVAL_TOLERANCE": "0.04",                                        # the adapter's override
        "ARRIVAL_TIMEOUT_S": repr(DEFAULTS.arrival_timeout_s),              # contract defaults
        "SETPOINT_EXPIRY_S": repr(DEFAULTS.setpoint_expiry_s),
        "START_LIMIT_TOLERANCE": repr(DEFAULTS.start_limit_tolerance)}
    assert nodes["arm"]["env"] == {"ROBOT_DESCRIPTION": base["ROBOT_DESCRIPTION"], "REF_END_EFFECTOR": "gripper"}


def test_tolerance_the_executor_would_refuse_is_a_render_error(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"].update(
        tolerances={"setpoint_expiry_s": 2.0}))
    with pytest.raises(RenderError, match=r"provides\.adapters\.ref_fake.*SETPOINT_EXPIRY_S"):
        render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws")


def test_pinned_variable_missing_from_env_is_refused(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"].update(
        env={"REF_BUS": "fake"}, pinned=["REF_ENABLE"]))
    with pytest.raises(RenderError, match=r"dora_moveit_package\.yaml: provides\.adapters\.ref_fake\.pinned: "
                                          r"REF_ENABLE not in env$"):
        render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws")


def test_py_path_nodes_run_with_the_rendering_python(ref_pkg, tmp_path):
    py = "/opt/some/venv/bin/python"
    app = nodes_of(render_flow([ref_pkg], request_from_preset([ref_pkg], "ref_read"), tmp_path, python=py))["app"]
    assert app["path"] == py
    assert app["args"].startswith(str(ref_pkg.root / "apps" / "print_state.py"))
    assert Path(app["args"].split()[0]).is_absolute()


def test_py_path_keeps_args_and_other_executables_stay(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["apps"]["print_state"].update(args="--once"),
                   files=(("bin/tool", ""),))
    app = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws"))["app"]
    assert app["args"] == f"{pkg.root / 'apps' / 'print_state.py'} --once"
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["apps"]["print_state"].update(path="bin/tool"),
                   files=(("bin/tool", ""),), name="pkg2")
    app = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws"))["app"]
    assert app["path"] == str(pkg.root / "bin" / "tool") and "args" not in app


def test_tolerance_the_executor_does_not_read_is_refused(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"].update(
        tolerances={"still_window_s": 0.3}))
    with pytest.raises(RenderError, match="still_window_s.*executor does not read"):
        render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws")
    ok = copy_pkg(tmp_path, name="pkg2")
    with pytest.raises(RenderError, match="stop_velocity.*executor does not read"):
        render_flow([ok], request_from_preset([ok], "ref_fake"), tmp_path / "ws",
                    extra_tolerances={"stop_velocity": 0.1})


def test_pinned_variables_written_explicitly(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_PROBE", "1")   # the shell's environment does not reach the output
    monkeypatch.setenv("REF_ENABLE", "1")

    def edit(d):
        d["provides"]["adapters"]["ref_fake"].update(env={"REF_ENABLE": "0"}, pinned=["REF_ENABLE"])
        d["provides"]["apps"]["moves"]["env"] = {"APP_MODE": "demo"}

    pkg = copy_pkg(tmp_path, edit)
    r = render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws")
    nodes = nodes_of(r)
    assert nodes["app"]["env"]["APP_PROBE"] == "0"
    assert nodes["app"]["env"]["APP_SCALE"] == "1.0" and nodes["app"]["env"]["APP_MODE"] == "demo"
    assert nodes["arm"]["env"]["REF_ENABLE"] == "0"
    assert yaml.safe_load(r.text)["nodes"][0]["env"]["REF_ENABLE"] == "0"


def test_set_overrides_a_declared_variable(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["flows"]["ref_moves"].update(set={"APP_SCALE": "0.1"}))
    req = request_from_preset([pkg], "ref_moves")
    assert nodes_of(render_flow([pkg], req, tmp_path / "ws"))["app"]["env"]["APP_SCALE"] == "0.1"
    req.set["APP_PROBE"] = "1"
    r = render_flow([pkg], req, tmp_path / "ws")
    assert nodes_of(r)["app"]["env"]["APP_PROBE"] == "1" and r.record["set"] == {"APP_SCALE": "0.1", "APP_PROBE": "1"}


def test_set_undeclared_variable_fails(tmp_path):
    pkg = copy_pkg(tmp_path)
    with pytest.raises(RenderError, match="APP_NOPE.*not declared"):
        render_flow([pkg], FlowRequest(adapter="ref_fake", app="moves", set={"APP_NOPE": "1"}), tmp_path / "ws")
    with pytest.raises(RenderError, match="APP_PROBE.*'2'"):
        render_flow([pkg], FlowRequest(adapter="ref_fake", app="moves", set={"APP_PROBE": "2"}), tmp_path / "ws")


def test_package_may_not_set_robot_description(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"].update(env={"ROBOT_DESCRIPTION": "x"}))
    with pytest.raises(RenderError, match=r"provides\.adapters\.ref_fake\.env\.ROBOT_DESCRIPTION"):
        render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws")


def test_placeholders_expand_to_absolute_paths(tmp_path):
    def edit(d):
        d["provides"]["adapters"]["ref_fake"].update(
            env={"DATA": "@PKG@/data", "LOG": "@FLOW_DIR@/arm.log", "WS": "@WORKSPACE@"}, args="--out @FLOW_DIR@")

    pkg = copy_pkg(tmp_path, edit)
    ws = tmp_path / "ws"
    arm = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_fake"), ws))["arm"]
    flow_dir = ws.resolve() / "flows" / "ref_fake"
    assert arm["env"]["DATA"] == f"{pkg.root}/data"
    assert arm["env"]["LOG"] == f"{flow_dir}/arm.log" and arm["env"]["WS"] == str(ws.resolve())
    assert arm["args"] == f"-m dora_moveit.controller.reference_setpoint --out {flow_dir}"


def test_model_placeholder_needs_a_model(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"].update(env={"M": "@MODEL@"}))
    with pytest.raises(RenderError, match="@MODEL@"):
        render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws")
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"].update(
        env={"M": "@MODEL@"}, model="build/ref_arm.xml"), name="pkg2")
    arm = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws"))["arm"]
    assert arm["env"]["M"] == str(pkg.root / "build" / "ref_arm.xml")


# ------------------------------------------------------------------------------------------------ backbone none


def test_read_flow_has_no_command_ports(ref_pkg, tmp_path):
    r = render_flow([ref_pkg], request_from_preset([ref_pkg], "ref_read"), tmp_path)
    nodes = nodes_of(r)
    assert list(nodes) == ["arm", "app"]
    assert nodes["arm"]["inputs"] == {"tick": "dora/timer/millis/20"}
    assert not set(nodes["arm"]["inputs"]) & set(CONTRACT_COMMAND_PORTS)
    assert nodes["app"]["inputs"] == {"arm_joint_state": {"source": "arm/arm_joint_state", "queue_size": 100},
                                      "arm_status": {"source": "arm/arm_status", "queue_size": 100}}
    assert not [o for n in nodes.values() for o in n.get("outputs", []) if o in CONTRACT_COMMAND_PORTS]
    assert "ARM_CONTROLLER_MODE" not in r.text


def test_read_adapter_needs_backbone_none(ref_pkg, tmp_path):
    with pytest.raises(RenderError, match="backbone"):
        render_flow([ref_pkg], FlowRequest(adapter="ref_read", app="print_state"), tmp_path)
    with pytest.raises(RenderError, match="backbone"):
        render_flow([ref_pkg], FlowRequest(adapter="ref_fake", app="print_state", backbone="none"), tmp_path)


def test_move_group_app_needs_the_backbone(tmp_path):
    pkg = copy_pkg(tmp_path)
    with pytest.raises(RenderError, match="move_group"):
        render_flow([pkg], FlowRequest(adapter="ref_read", app="moves", backbone="none"), tmp_path / "ws")


# ------------------------------------------------------------------------------------------------ packages


def test_manifest_1_0_package_gets_clear_error(tmp_path, capsys):
    pkg = load_package(PKG_1_0)
    with pytest.raises(RenderError, match=r"declares no adapter nodes.*provides\.adapters"):
        render_flow([pkg], FlowRequest(adapter="ref_fake", app="print_state"), tmp_path)
    rc = cli().main(["--package", str(PKG_1_0), "--workspace", str(tmp_path), "--adapter", "ref_fake",
                     "--app", "print_state"])
    err = capsys.readouterr().err
    assert rc == 2 and "provides.adapters" in err and len(err.strip().splitlines()) == 1


def test_duplicate_names_across_packages_fail(tmp_path):
    a = copy_pkg(tmp_path, name="a")
    b = copy_pkg(tmp_path, lambda d: d.update(package="other-package"), name="b")
    with pytest.raises(RenderError, match=r"ref-arm-package.*other-package|other-package.*ref-arm-package"):
        render_flow([a, b], request_from_preset([a], "ref_fake"), tmp_path / "ws")
    with pytest.raises(RenderError, match="adapter 'ref_fake'.*ref-arm-package.*other-package"):
        find([a, b], "adapter", "ref_fake")


def test_find_reports_unknown_names_with_package(ref_pkg):
    pkg, adapter = find([ref_pkg], "adapter", "ref_fake")
    assert pkg is ref_pkg and adapter.kind == "fake"
    with pytest.raises(RenderError, match="no app 'nope'.*ref-arm-package"):
        find([ref_pkg], "app", "nope")
    with pytest.raises(RenderError, match="kind"):
        find([ref_pkg], "widget", "x")


# ------------------------------------------------------------------------------------------------ render id, write


def test_render_id_stable_and_in_banner(ref_pkg, tmp_path):
    a = render_flow([ref_pkg], request_from_preset([ref_pkg], "ref_fake"), tmp_path)
    b = render_flow([ref_pkg], request_from_preset([ref_pkg], "ref_fake"), tmp_path)
    assert re.fullmatch(r"[0-9a-f]{16}", a.render_id) and a.render_id == b.render_id and a.text == b.text
    assert a.text.splitlines()[0] == f"# render id: {a.render_id}"
    assert a.record["render_id"] == a.render_id
    body = a.text.split("\n", 1)[1]
    rec = {k: v for k, v in a.record.items() if k != "render_id"}
    assert a.render_id == hashlib.sha256(
        (body + json.dumps(rec, sort_keys=True)).encode("utf-8")).hexdigest()[:16]
    c = render_flow([ref_pkg], FlowRequest(adapter="ref_fake", app="print_state", planner="ompl"), tmp_path)
    assert c.render_id != a.render_id
    assert yaml.safe_load(a.text) == a.dataflow


def test_written_files(ref_pkg, tmp_path):
    r = render_flow([ref_pkg], request_from_preset([ref_pkg], "ref_fake"), tmp_path)
    out = write_rendered(r, tmp_path)
    assert out == tmp_path.resolve() / "flows" / "ref_fake" / "ref_fake.gen.yml"
    assert out.read_text() == r.text
    assert json.loads((out.parent / "render.json").read_text()) == r.record
    assert sorted(p.name for p in out.parent.iterdir()) == ["ref_fake.gen.yml", "render.json"]


def test_record_contents(ref_pkg, tmp_path):
    r = render_flow([ref_pkg], request_from_preset([ref_pkg], "ref_fake"), tmp_path)
    rec = r.record
    assert rec["name"] == "ref_fake" and rec["python"] and Path(rec["python"]).is_absolute()
    assert rec["arm"]["name"] == "ref_arm" and rec["arm"]["description"] == str(ref_pkg.provides_arms["ref_arm"])
    assert rec["adapter"]["name"] == "ref_fake" and rec["app"]["name"] == "print_state" and rec["fragments"] == []
    assert rec["packages"][0]["name"] == "ref-arm-package" and rec["packages"][0]["path"] == str(ref_pkg.root)
    assert rec["packages"][0]["manifest_version"] == "1.2" and rec["packages"][0]["requires_ok"] is True
    assert "commit" in rec["packages"][0] and "commit" in rec["core"]
    assert rec["env"]["trajectory_executor"]["ARM_CONTROLLER_MODE"] == "setpoint"
    assert "--flow" not in rec["command"] and "--adapter" in rec["command"]
    assert f"#   {rec['command']}" in r.text.splitlines()[:4]


def test_preset_and_explicit_request_render_the_same(ref_pkg, tmp_path):
    a = render_flow([ref_pkg], request_from_preset([ref_pkg], "ref_read"), tmp_path)
    b = render_flow([ref_pkg], FlowRequest(adapter="ref_read", app="print_state", backbone="none", name="ref_read"),
                    tmp_path)
    assert a.text == b.text and a.render_id == b.render_id


def test_failed_render_keeps_previous(tmp_path, capsys):
    pkg = copy_pkg(tmp_path)
    ws = tmp_path / "ws"
    base = ["--package", str(pkg.root), "--workspace", str(ws), "--flow", "ref_moves"]
    assert cli().main(base) == 0
    flow_dir = ws / "flows" / "ref_moves"
    before = {p.name: p.read_bytes() for p in flow_dir.iterdir()}
    capsys.readouterr()
    assert cli().main(base + ["--set", "APP_NOPE=1"]) == 2
    err = capsys.readouterr().err
    assert "APP_NOPE" in err and len(err.strip().splitlines()) == 1
    assert {p.name: p.read_bytes() for p in flow_dir.iterdir()} == before
    assert sorted(p.name for p in ws.rglob("*")) == sorted(["flows", "ref_moves", *before])


def test_failed_write_keeps_previous(tmp_path, monkeypatch, capsys):
    import dora_moveit.render.render as render_mod

    pkg = copy_pkg(tmp_path)
    ws = tmp_path / "ws"
    base = ["--package", str(pkg.root), "--workspace", str(ws), "--flow", "ref_moves"]
    assert cli().main(base) == 0
    flow_dir = ws / "flows" / "ref_moves"
    before = {p.name: p.read_bytes() for p in flow_dir.iterdir()}

    def broken_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(render_mod.os, "replace", broken_replace)
    assert cli().main(base + ["--set", "APP_SCALE=0.5"]) == 1
    assert "disk full" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in flow_dir.iterdir()} == before


# ------------------------------------------------------------------------------------------------ fragments

CAM_FRAGMENT = """nodes:
  - id: cam
    path: cam.py
    inputs: {tick: dora/timer/millis/100, state: arm/arm_joint_state}
    outputs: [img]
    env: {CAM_OUT: "@FLOW_DIR@/cam"}
"""


def cam_pkg(tmp_path, edit=None, fragment=CAM_FRAGMENT, name="pkg"):
    def full_edit(d):
        d["provides"]["fragments"] = {"camera": "fragments/camera.yml"}
        d["provides"]["apps"]["moves"]["inputs"] = {"img": "cam/img"}
        d["provides"]["flows"]["ref_cam"] = {"adapter": "ref_fake", "app": "moves", "fragments": ["camera"]}
        if edit:
            edit(d)

    return copy_pkg(tmp_path, full_edit, name=name,
                    files=(("fragments/camera.yml", fragment), ("fragments/cam.py", "")))


def test_fragment_merged_and_app_reads_it(tmp_path):
    pkg = cam_pkg(tmp_path)
    r = render_flow([pkg], request_from_preset([pkg], "ref_cam"), tmp_path / "ws")
    nodes = nodes_of(r)
    assert list(nodes)[-1] == "cam"
    assert nodes["cam"]["path"] == r.record["python"]
    assert nodes["cam"]["args"] == str(pkg.root / "fragments" / "cam.py")
    assert nodes["cam"]["inputs"]["state"] == "arm/arm_joint_state"
    assert nodes["cam"]["env"]["CAM_OUT"] == str((tmp_path / "ws").resolve() / "flows" / "ref_cam" / "cam")
    assert nodes["app"]["inputs"]["img"] == "cam/img"
    assert r.record["fragments"] == [{"name": "camera", "package": "ref-arm-package",
                                      "path": str(pkg.root / "fragments" / "camera.yml")}]


def test_adapter_may_read_a_fragment_output_it_declares(tmp_path):
    pkg = cam_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"]["inputs"].update(sync="cam/img"))
    nodes = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_cam"), tmp_path / "ws"))
    assert nodes["arm"]["inputs"]["sync"] == "cam/img"


@pytest.mark.parametrize("port", ["joint_setpoint", "stop", "estop", "release", "joint_trajectory"])
def test_fragment_output_wired_into_arm_command_input_is_refused(tmp_path, port):
    pkg = cam_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"]["inputs"].update({port: "cam/img"}))
    with pytest.raises(RenderError, match=rf"camera\.yml.*fragment:camera.*'cam'.*arm.*{port}"):
        render_flow([pkg], request_from_preset([pkg], "ref_cam"), tmp_path / "ws")


def test_fragment_output_wired_into_backbone_input_is_refused(tmp_path):
    """A fragment cannot add inputs to a backbone node (it may not use the id); the guard after the merge still
    catches one if a part of the flow wires it, and names the fragment."""
    from dora_moveit.render.render import check_backbone_sources

    nodes = [{"id": "trajectory_executor", "inputs": {"trajectory": "cam/img"}},
             {"id": "cam", "path": "/x/cam.py", "outputs": ["img"]}]
    with pytest.raises(RenderError, match=r"fragment:camera.*'cam'.*trajectory_executor.*trajectory"):
        check_backbone_sources(nodes, {"cam": ("fragment:camera", Path("/p/fragments/camera.yml"))}, adapter_inputs={})


def test_adapter_input_on_a_command_port_is_refused(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"]["inputs"].update(
        estop="dora/timer/millis/10"))
    with pytest.raises(RenderError, match=r"provides\.adapters\.ref_fake\.inputs\.estop.*command port"):
        render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws")


@pytest.mark.parametrize("bad,match", [
    ("nodes:\n  - id: arm_gate\n    path: cam.py\n", "fragment:camera.*arm_gate.*reserved"),
    ("nodes:\n  - id: cam\n    path: cam.py\n    outputs: [stop]\n", "fragment:camera.*'stop'"),
    ("nodes:\n  - id: cam\n    path: ../../outside.py\n", "outside the package"),
    ("graph: {}\n", "nodes"),
])
def test_bad_fragment_is_refused_naming_it(tmp_path, bad, match):
    pkg = cam_pkg(tmp_path, lambda d: d["provides"]["apps"]["moves"].pop("inputs"), fragment=bad)
    with pytest.raises(RenderError, match=match) as exc:
        render_flow([pkg], request_from_preset([pkg], "ref_cam"), tmp_path / "ws")
    assert "camera.yml" in str(exc.value)


def test_app_input_clashing_with_move_group_wiring_is_refused(tmp_path):
    pkg = cam_pkg(tmp_path, lambda d: d["provides"]["apps"]["moves"]["inputs"].update(gate_status="cam/img"))
    with pytest.raises(RenderError, match=r"provides\.apps\.moves\.inputs\.gate_status"):
        render_flow([pkg], request_from_preset([pkg], "ref_cam"), tmp_path / "ws")


# ------------------------------------------------------------------------------------------------ CLI


def test_cli_check_writes_nothing_and_list(ref_pkg, tmp_path, capsys):
    rc = cli().main(["--package", str(REF_PKG_DIR), "--workspace", str(tmp_path), "--flow", "ref_fake", "--check"])
    out = capsys.readouterr().out
    assert rc == 0 and "render id:" in out and not (tmp_path / "flows").exists()
    assert cli().main(["--list", "--package", str(REF_PKG_DIR)]) == 0
    out = capsys.readouterr().out
    for word in ("ref_arm", "ref_fake", "ref_read", "print_state"):
        assert word in out


def test_cli_usage_errors_exit_2(tmp_path, capsys):
    m = cli()
    assert m.main(["--package", str(REF_PKG_DIR), "--flow", "ref_fake"]) == 2           # no --workspace
    assert m.main(["--package", str(REF_PKG_DIR), "--workspace", str(tmp_path)]) == 2   # no --flow / --adapter
    assert m.main(["--package", str(REF_PKG_DIR), "--workspace", str(tmp_path), "--flow", "ref_fake",
                   "--adapter", "ref_fake"]) == 2
    assert m.main(["--package", str(REF_PKG_DIR), "--workspace", str(tmp_path), "--flow", "ref_fake",
                   "--set", "NOEQUALS"]) == 2
    assert m.main(["--package", str(tmp_path / "nowhere"), "--workspace", str(tmp_path), "--flow", "x"]) == 2
    for line in capsys.readouterr().err.strip().splitlines():
        assert line.startswith(("dora-moveit-render: ", "/"))


def test_cli_explicit_form_matches_preset(tmp_path):
    m = cli()
    assert m.main(["--package", str(REF_PKG_DIR), "--workspace", str(tmp_path / "a"), "--flow", "ref_read"]) == 0
    assert m.main(["--package", str(REF_PKG_DIR), "--workspace", str(tmp_path / "b"), "--adapter", "ref_read",
                   "--app", "print_state", "--name", "ref_read"]) == 0
    a = (tmp_path / "a" / "flows" / "ref_read" / "ref_read.gen.yml").read_text()
    b = (tmp_path / "b" / "flows" / "ref_read" / "ref_read.gen.yml").read_text()
    # same flow; only the workspace (in the command line of the banner) differs, and so the render id
    body_a = a.split("\n", 1)[1].replace(str((tmp_path / "a").resolve()), "W")
    body_b = b.split("\n", 1)[1].replace(str((tmp_path / "b").resolve()), "W")
    assert body_a == body_b


# ------------------------------------------------------------------------------------------------ app override


def test_app_override_renders_a_core_app(ref_pkg, tmp_path):
    from dora_moveit.description.package import App

    script = tmp_path / "core_app.py"
    script.write_text("")
    app = App(name="core_l2", path=script, module=None, uses=("move_group",), env={"L2_RECORD": "@FLOW_DIR@/r.jsonl"})
    r = render_flow([ref_pkg], FlowRequest(adapter="ref_sim", app="core_l2", name="l2"), tmp_path / "ws",
                    app_override=app)
    node = nodes_of(r)["app"]
    assert node["args"].startswith(str(script)) and node["outputs"][0] == "plan_request"
    assert node["inputs"]["gate_status"] == "arm_gate/gate_status"
    assert node["env"]["L2_RECORD"] == str((tmp_path / "ws" / "flows" / "l2" / "r.jsonl").resolve())
    assert r.record["app"] == {"name": "core_l2", "package": None, "uses": ["move_group"]}
    with pytest.raises(RenderError, match="app_override"):
        render_flow([ref_pkg], FlowRequest(adapter="ref_sim", app="other"), tmp_path / "ws", app_override=app)


# ------------------------------------------------------------------------------------------------ arm inputs, safety


@pytest.mark.parametrize("key,src", [
    ("trajectory", "planner/trajectory"),
    ("plan", "app/plan_request"),
    ("status", "trajectory_executor/execution_status"),
    ("ik", "ik_solver/ik_solution"),
    ("scene", "planning_scene/scene_update"),
])
def test_adapter_input_from_a_core_node_other_than_the_gate_is_refused(tmp_path, key, src):
    """The arm reads the core only through arm_gate: an adapter input from any other backbone node is refused,
    naming the adapter, the input and its source."""
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"]["inputs"].update({key: src}))
    with pytest.raises(RenderError, match=rf"provides\.adapters\.ref_fake\.inputs\.{key}: .*{src}"):
        render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws")


def test_adapter_input_from_a_core_node_is_refused_in_a_read_flow(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_read"]["inputs"].update(
        state="app/arm_joint_state"))
    with pytest.raises(RenderError, match=r"provides\.adapters\.ref_read\.inputs\.state: .*app/arm_joint_state"):
        render_flow([pkg], request_from_preset([pkg], "ref_read"), tmp_path / "ws")


def test_adapter_may_read_the_gate_status_and_timers(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"]["inputs"].update(
        gate="arm_gate/gate_status", slow="dora/timer/millis/500"))
    nodes = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws"))
    assert nodes["arm"]["inputs"]["gate"] == "arm_gate/gate_status"
    assert nodes["arm"]["inputs"]["slow"] == "dora/timer/millis/500"


@pytest.mark.parametrize("src,match", [
    ("trajectory_executor/setpoint_out", r"only arm_gate may read"),
    ("arm_gate/joint_setpoint", r"only arm may read the gate's command outputs"),
])
def test_render_refuses_wiring_l0_would_fail(tmp_path, src, match):
    """The renderer runs L0's safety wiring check on the flow before it returns (and so before the CLI writes)."""
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["apps"]["moves"].update(inputs={"spy": src}))
    with pytest.raises(RenderError, match=rf"flow ref_moves: nodes: .*{match}"):
        render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws")


def test_render_refuses_an_input_from_a_missing_node_or_output(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["apps"]["moves"].update(inputs={"x": "nowhere/out"}))
    with pytest.raises(RenderError, match=r"flow ref_moves: nodes: .*source node 'nowhere' does not exist"):
        render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws")
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["apps"]["moves"].update(inputs={"x": "arm/nothing"}),
                   name="pkg2")
    with pytest.raises(RenderError, match=r"declares no output 'nothing'"):
        render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws")


def test_cli_writes_nothing_for_unsafe_wiring(tmp_path, capsys):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["apps"]["moves"].update(
        inputs={"spy": "trajectory_executor/setpoint_out"}))
    ws = tmp_path / "ws"
    assert cli().main(["--package", str(pkg.root), "--workspace", str(ws), "--flow", "ref_moves"]) != 0
    assert "only arm_gate may read" in capsys.readouterr().err
    assert not (ws / "flows" / "ref_moves").exists() or not any((ws / "flows" / "ref_moves").iterdir())


# ------------------------------------------------------------------------------------------------ MoveGroup apps


def test_move_group_app_config_module_written_empty(monkeypatch, tmp_path):
    """MoveGroup calls load_config(): ROBOT_DESCRIPTION is set, so ROBOT_CONFIG_MODULE from the shell would make it
    fail (both set); the renderer writes it empty for every app with uses: [move_group]."""
    monkeypatch.setenv("ROBOT_CONFIG_MODULE", "some.robot.config")
    pkg = copy_pkg(tmp_path)
    nodes = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws"))
    assert nodes["app"]["env"]["ROBOT_CONFIG_MODULE"] == ""
    plain = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws"))
    assert "ROBOT_CONFIG_MODULE" not in plain["app"]["env"]


@pytest.mark.parametrize("where", ["env", "vars"])
def test_move_group_app_may_not_set_config_module(tmp_path, where):
    value = "x.y" if where == "env" else {"default": "x.y"}
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["apps"]["moves"].setdefault(where, {}).update(
        ROBOT_CONFIG_MODULE=value))
    with pytest.raises(RenderError, match=rf"provides\.apps\.moves\.{where}\.ROBOT_CONFIG_MODULE"):
        render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws")


# ------------------------------------------------------------------------------------------------ gripper


def test_gripper_wiring_when_declared(tmp_path):
    pkg = copy_pkg(tmp_path)
    r = render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws")
    nodes = nodes_of(r)
    assert nodes["arm"]["inputs"]["end_effector"] == "arm_gate/end_effector"
    assert nodes["arm_gate"]["inputs"]["end_effector_in"] == "app/end_effector_request"
    assert "end_effector" in nodes["arm_gate"]["outputs"]
    assert "end_effector_request" in nodes["app"]["outputs"]


def test_gripper_wiring_without_move_group_app(tmp_path):
    pkg = load_package(REF_PKG_DIR)
    r = render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws")
    nodes = nodes_of(r)
    assert nodes["arm"]["inputs"]["end_effector"] == "arm_gate/end_effector"
    assert "end_effector" in nodes["arm_gate"]["outputs"]
    assert "end_effector_in" not in nodes["arm_gate"]["inputs"]
    assert "outputs" not in nodes["app"]


def test_no_gripper_wiring_without_declaration(tmp_path):
    pkg = copy_pkg(tmp_path, no_gripper)
    r = render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws")
    assert "end_effector" not in r.text
    pkg = load_package(REF_PKG_DIR)
    r = render_flow([pkg], request_from_preset([pkg], "ref_sim"), tmp_path / "ws")
    assert "end_effector" not in r.text


def test_read_only_flow_has_no_gripper_wiring(tmp_path):
    pkg = load_package(REF_PKG_DIR)
    r = render_flow([pkg], request_from_preset([pkg], "ref_read"), tmp_path / "ws")
    assert "end_effector" not in r.text


def test_adapter_input_end_effector_refused(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"]["inputs"].update(
        end_effector="dora/timer/millis/10"))
    with pytest.raises(RenderError, match=r"provides\.adapters\.ref_fake\.inputs\.end_effector.*command port"):
        render_flow([pkg], request_from_preset([pkg], "ref_fake"), tmp_path / "ws")


def test_move_group_app_gets_the_end_effector_env_when_declared(tmp_path):
    pkg = copy_pkg(tmp_path)
    nodes = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws"))
    assert nodes["app"]["env"]["DORA_MOVEIT_END_EFFECTOR"] == "gripper"


def test_no_end_effector_env_without_a_gripper_or_move_group(tmp_path):
    pkg = copy_pkg(tmp_path, no_gripper)
    assert "DORA_MOVEIT_END_EFFECTOR" not in render_flow([pkg], request_from_preset([pkg], "ref_moves"),
                                                         tmp_path / "ws").text
    ref = load_package(REF_PKG_DIR)
    for flow in ("ref_fake", "ref_sim", "ref_read"):   # print_state uses no MoveGroup; ref_sim has no gripper
        assert "DORA_MOVEIT_END_EFFECTOR" not in render_flow([ref], request_from_preset([ref], flow),
                                                             tmp_path / "ws").text


@pytest.mark.parametrize("where", ["env", "vars"])
def test_move_group_app_may_not_set_the_end_effector_env(tmp_path, where):
    value = "gripper" if where == "env" else {"default": "gripper"}
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["apps"]["moves"].setdefault(where, {}).update(
        DORA_MOVEIT_END_EFFECTOR=value))
    with pytest.raises(RenderError, match=rf"provides\.apps\.moves\.{where}\.DORA_MOVEIT_END_EFFECTOR"):
        render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws")


def test_arm_command_app_on_the_reference_arm(tmp_path):
    from dora_moveit.description.package import BUILTIN_PACKAGES

    pkgs = [load_package(REF_PKG_DIR), load_package(BUILTIN_PACKAGES["arm_command"])]
    fake = nodes_of(render_flow(pkgs, FlowRequest(adapter="ref_fake", app="arm_command",
                                                  set={"ARM_API_APP_PORT": "off"}), tmp_path / "ws"))["app"]
    assert fake["args"] == "-m dora_moveit.nodes.arm_command" and fake["inputs"]["tick"] == "dora/timer/millis/50"
    assert fake["env"]["DORA_MOVEIT_END_EFFECTOR"] == "gripper" and "end_effector_request" in fake["outputs"]
    assert (fake["env"]["ARM_API_OPERATOR_PORT"], fake["env"]["ARM_API_APP_PORT"]) == ("9988", "off")
    sim = nodes_of(render_flow(pkgs, FlowRequest(adapter="ref_sim", app="arm_command"), tmp_path / "ws"))["app"]
    assert "DORA_MOVEIT_END_EFFECTOR" not in sim["env"] and sim["env"]["ARM_COMMAND_MOTION_TIMEOUT_S"] == "30"


# ------------------------------------------------------------------------------------------------ arm-exec/2 plumbing


def test_move_group_app_gets_the_executors_arrival_tolerance(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["adapters"]["ref_fake"].update(
        tolerances={"arrival_tolerance": 0.04}))
    nodes = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws"))
    assert nodes["app"]["env"]["ARRIVAL_TOLERANCE"] == nodes["trajectory_executor"]["env"]["ARRIVAL_TOLERANCE"] == "0.04"
    nodes = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws2"))
    assert nodes["app"]["env"]["ARRIVAL_TOLERANCE"] == "0.04"
    nodes = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws3",
                                 extra_tolerances={"arrival_tolerance": 0.05}))
    assert nodes["app"]["env"]["ARRIVAL_TOLERANCE"] == nodes["trajectory_executor"]["env"]["ARRIVAL_TOLERANCE"] == "0.05"


def test_plain_app_has_no_arrival_tolerance(ref_pkg, tmp_path):
    nodes = nodes_of(render_flow([ref_pkg], request_from_preset([ref_pkg], "ref_fake"), tmp_path))
    assert "ARRIVAL_TOLERANCE" not in nodes["app"]["env"]


def test_package_may_not_set_arrival_tolerance_on_a_move_group_app(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["apps"]["moves"]["vars"].update(
        ARRIVAL_TOLERANCE={"default": "0.1"}))
    with pytest.raises(RenderError, match="ARRIVAL_TOLERANCE"):
        render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws")


def test_app_arm_streams_get_a_queue_of_100(tmp_path):
    pkg = copy_pkg(tmp_path)
    r = render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws")
    nodes = nodes_of(r)
    assert nodes["app"]["inputs"]["arm_joint_state"] == {"source": "arm/arm_joint_state", "queue_size": 100}
    assert nodes["app"]["inputs"]["gate_status"] == "arm_gate/gate_status"
    # the core nodes keep plain strings
    assert nodes["planning_scene"]["inputs"]["robot_state"] == "arm/arm_joint_state"
    assert nodes["trajectory_executor"]["inputs"]["arm_status"] == "arm/arm_status"
    assert "queue_size: 100" in r.text


def test_plain_app_arm_streams_get_a_queue_of_100(ref_pkg, tmp_path):
    nodes = nodes_of(render_flow([ref_pkg], request_from_preset([ref_pkg], "ref_fake"), tmp_path))
    assert nodes["app"]["inputs"] == {
        "arm_joint_state": {"source": "arm/arm_joint_state", "queue_size": 100},
        "arm_status": {"source": "arm/arm_status", "queue_size": 100}}


def test_arm_status_manifest_input_is_keyed_on_the_source(tmp_path):
    pkg = copy_pkg(tmp_path, lambda d: d["provides"]["apps"]["moves"].update(
        inputs={"status": "arm/arm_status", "other": "dora/timer/millis/50"}))
    inputs = nodes_of(render_flow([pkg], request_from_preset([pkg], "ref_moves"), tmp_path / "ws"))["app"]["inputs"]
    assert inputs["status"] == {"source": "arm/arm_status", "queue_size": 100}
    assert inputs["other"] == "dora/timer/millis/50"


def test_builtin_arm_command_flow_wires_arm_status_and_arrival_tolerance(ref_pkg, tmp_path):
    from dora_moveit.arm_api import ARM_COMMAND_PACKAGE

    cmd = load_package(ARM_COMMAND_PACKAGE)
    r = render_flow([ref_pkg, cmd], FlowRequest(adapter="ref_fake", app="arm_command"), tmp_path)
    nodes = nodes_of(r)
    assert nodes["app"]["inputs"]["arm_status"] == {"source": "arm/arm_status", "queue_size": 100}
    assert nodes["app"]["inputs"]["arm_joint_state"] == {"source": "arm/arm_joint_state", "queue_size": 100}
    assert nodes["app"]["env"]["ARRIVAL_TOLERANCE"] == nodes["trajectory_executor"]["env"]["ARRIVAL_TOLERANCE"]


def test_arm_command_never_holds_the_adapter_with_backpressure(ref_pkg, tmp_path):
    # in dora 1.1 a queue_policy: backpressure input holds its producer's send_output while its queue is full (up
    # to 60 s): an app above the adapter must never stall the arm's control loop (ARM_STREAM_QUEUE_SIZE)
    from dora_moveit.arm_api import ARM_COMMAND_PACKAGE

    for adapter in ("ref_fake", "ref_sim"):
        r = render_flow([ref_pkg, load_package(ARM_COMMAND_PACKAGE)], FlowRequest(adapter=adapter, app="arm_command"),
                        tmp_path / adapter)
        for node in r.dataflow["nodes"]:
            for spec in (node.get("inputs") or {}).values():
                assert not (isinstance(spec, dict) and "queue_policy" in spec), (adapter, node["id"], spec)
