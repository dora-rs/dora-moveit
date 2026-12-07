"""dora_moveit/contracts/port_types.yaml registers every port the core operators send or receive."""

import ast
from pathlib import Path

import yaml

from dora_moveit.description.ports import PORT_TYPE_FIELDS, load_port_types
from dora_moveit.description.versions import PACKAGE_CONTRACTS, fingerprint, load_versions

REPO = Path(__file__).resolve().parents[3]
CORE = REPO / "dora_moveit" / "dora_moveit"
ID_NAMES = {"input_id", "event_id", "output_id"}


def _strings(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return [s for e in node.elts for s in _strings(e)]
    return []


def _is_event_id(node):
    if isinstance(node, ast.Name) and node.id in ID_NAMES:
        return True
    return isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value == "id"


def ports_used_by_core():
    """Port names in send_output("...") and in comparisons with input_id / event_id / event["id"]."""
    used = set()
    for path in CORE.rglob("*.py"):
        if "conformance" in path.relative_to(CORE).parts:  # the checks' probe and app are not core operators
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "send_output" and node.args:
                names = _strings(node.args[0])
                assert names, f"{path}:{node.lineno}: send_output with a computed port name"
                used.update(names)
            elif isinstance(node, ast.Compare):
                sides = [node.left, *node.comparators]
                if any(_is_event_id(s) for s in sides):
                    for s in sides:
                        used.update(_strings(s))
    return used


def test_scan_finds_known_ports():
    used = ports_used_by_core()
    assert {"setpoint_out", "trajectory", "plan_request", "tick"} <= used


def test_core_operators_only_use_registered_ports():
    registered = {t.name.split("/")[0] for t in load_port_types()}
    used = ports_used_by_core()
    assert used <= registered, sorted(used - registered)


def test_every_registered_port_is_used():
    # a deprecated port is one the core no longer reads or sends: it may have no core user
    registered = {t.name.split("/")[0] for t in load_port_types() if not t.deprecated}
    unused = registered - ports_used_by_core()
    assert not unused, sorted(unused)


def test_deprecated_ports_carry_a_reason():
    deprecated = {t.name: t.deprecated for t in load_port_types() if t.deprecated}
    # joint_state and robot_state stay: since A2 they carry arm_joint_state JSON (IK seed, planning scene)
    assert set(deprecated) == {"joint_commands/v1", "joint_positions/v1"}
    assert all(deprecated.values())


def test_contract_ports_registered():
    registered = {t.name for t in load_port_types()}
    assert {"arm_joint_state/v1", "arm_status/v1", "joint_setpoint/v1", "joint_trajectory/v1", "stop/v1",
            "estop/v1", "release/v1", "halt/v1", "gate_status/v1", "setpoint_out/v1", "trajectory_out/v1",
            "stop_request/v1", "estop_request/v1", "release_request/v1"} <= registered


def test_port_type_entries_are_complete():
    for t in load_port_types():
        assert t.name.endswith("/v1") and t.encoding and (t.producers or t.consumers), t.name


def test_unknown_key_rejected(tmp_path):
    data = yaml.safe_load((PACKAGE_CONTRACTS / "port_types.yaml").read_text())
    data["types"][0]["unit_"] = "m"
    p = tmp_path / "port_types.yaml"
    p.write_text(yaml.safe_dump(data))
    try:
        load_port_types(p)
    except ValueError as e:
        assert "unit_" in str(e)
    else:
        raise AssertionError("unknown key accepted")


def test_fingerprint_matches_versions_table():
    assert load_versions()["port_types"].fingerprint == fingerprint(PORT_TYPE_FIELDS)


def test_arm_command_consumes_arm_status():
    by_name = {t.name: t for t in load_port_types()}
    assert "nodes.arm_command" in by_name["arm_status/v1"].consumers
