import json

import pytest

from dora_moveit.arm_api.wire import COMMANDS, GRIPPER_CMDS, MOTION_CMDS, BadRequest, make_reply, parse_request


@pytest.mark.parametrize("raw", [
    b'{"cmd": "status"}', b'{"cmd": "capabilities", "id": "a-1"}', b'{"cmd": "motion", "motion_id": "m1"}',
    b'{"cmd": "move_named", "name": "home", "plan_only": true, "chain": "main"}',
    b'{"cmd": "move_joints", "positions": [0, 0.5, -0.5, 1]}', b'{"cmd": "move_joints", "joints": {"j1": 0.1}}',
    b'{"cmd": "move_pose", "position": [0.3, 0, 0.3], "orientation": [0, 0, 0, 1]}',
    b'{"cmd": "move_relative", "dz": 0.02}', b'{"cmd": "gripper", "position": 1.5, "effort": null}',
    b'{"cmd": "gripper_close", "effort": 0.3}', b'{"cmd": "stop"}', b'{"cmd": "estop", "reason": 7}',
    b'{"cmd": "release"}'])
def test_valid_requests_parse(raw):
    assert parse_request(raw)["cmd"] == json.loads(raw)["cmd"]


@pytest.mark.parametrize("raw", [
    b"not json", b"[1]", b'{"id": "a"}', b'{"cmd": 3}', b'{"cmd": "fly"}', b'{"cmd": "move_named"}',
    b'{"cmd": "move_named", "name": 3}', b'{"cmd": "move_named", "name": "home", "plan_only": "yes"}',
    b'{"cmd": "move_named", "name": "home", "motion_id": "bad id"}',
    b'{"cmd": "move_joints"}', b'{"cmd": "move_joints", "positions": [0, 0], "joints": {"j1": 0}}',
    b'{"cmd": "move_joints", "positions": [0, true]}', b'{"cmd": "move_pose", "position": [0, 0, NaN]}',
    b'{"cmd": "move_pose", "position": [0, 0]}',
    b'{"cmd": "move_pose", "position": [0, 0, 0], "orientation": [0, 0, 1]}',
    b'{"cmd": "move_relative", "dx": 1e400}', b'{"cmd": "gripper"}', b'{"cmd": "gripper", "position": true}',
    b'{"cmd": "motion"}', b'{"cmd": "stop", "motion_id": 5}', b"[" * 100000,
    b'{"cmd": "status", "n": ' + b"1" * 5000 + b"}", b"\xff\xfe"])
def test_bad_requests_raise_bad_request(raw):
    with pytest.raises(BadRequest):
        parse_request(raw)


def test_bad_request_carries_decoded_object():
    with pytest.raises(BadRequest) as e:
        parse_request(b'{"cmd": "fly", "id": "x"}')
    assert e.value.obj == {"cmd": "fly", "id": "x"} and e.value.reason
    with pytest.raises(BadRequest) as e:
        parse_request(b"nope")
    assert e.value.obj is None


def test_reply_envelope():
    assert make_reply({"cmd": "status", "id": "r1"}, "ok") == {
        "v": 1, "id": "r1", "cmd": "status", "result": "ok", "reason": "", "ok": True}
    r = make_reply({"cmd": "x" * 100, "id": "bad id!"}, "bad_request", "unknown cmd")
    assert r["id"] is None and r["cmd"] == "x" * 32 and r["ok"] is False
    assert make_reply(None, "bad_request")["cmd"] is None
    assert make_reply({"cmd": "motion"}, "ok", motion_id="m1")["motion_id"] == "m1"


def test_command_table():
    assert set(COMMANDS) == {"capabilities", "status", "motion", *MOTION_CMDS, *GRIPPER_CMDS, "stop", "estop", "release"}
    assert COMMANDS["release"].ports == ("operator",)
    assert all(COMMANDS[c].ports == ("app", "operator") for c in COMMANDS if c != "release")
    assert set(COMMANDS["move_pose"].params) == {"position", "orientation", "plan_only", "motion_id", "chain"}
    assert set(COMMANDS["move_joints"].params) == {"positions", "joints", "plan_only", "motion_id", "chain"}


def test_estop_is_never_refused_for_id_or_reason():
    req = parse_request(b'{"cmd": "estop", "id": "bad id", "reason": {"x": 1}}')
    assert req["cmd"] == "estop" and make_reply(req, "ok")["id"] is None
    assert parse_request(b'{"cmd": "estop", "id": 5}')["cmd"] == "estop"
    assert make_reply(parse_request(b'{"cmd": "estop", "id": "e1"}'), "ok")["id"] == "e1"
    for raw in (b"[1]", b'{"id": "a"}', b'{"cmd": 3}'):
        with pytest.raises(BadRequest):
            parse_request(raw)


def test_huge_integer_is_not_a_number():
    with pytest.raises(BadRequest):
        parse_request(b'{"cmd": "move_relative", "dx": ' + b"9" * 4000 + b"}")


def test_make_reply_drops_an_unencodable_cmd():
    assert make_reply({"cmd": "\ud800"}, "bad_request", "unknown cmd")["cmd"] is None
    assert make_reply({"cmd": "café"}, "ok")["cmd"] == "café"
