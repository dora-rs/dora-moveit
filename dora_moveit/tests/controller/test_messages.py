import dataclasses
import json

import pyarrow as pa
import pytest

from dora_moveit.controller.messages import (
    ARM_CONTROLLER_FIELDS,
    CONTRACT_VERSION,
    DEFAULTS,
    SETPOINT_EXPIRY_MAX_S,
    ArmStatus,
    Ack,
    ChainState,
    ChainTarget,
    ContractError,
    EndEffectorCommand,
    EndEffectorRefused,
    EndEffectorState,
    EstopState,
    ExecState,
    JointState,
    Setpoint,
    SourceStamp,
    U64_MAX,
    TrajPoint,
    Trajectory,
    chain_spec,
    decode_end_effector,
    decode_estop,
    decode_request,
    decode_setpoint,
    decode_state,
    decode_status,
    decode_trajectory,
    encode,
    end_effector_id,
    order_by_description,
    valid_expires_in,
)
from dora_moveit.description.versions import fingerprint, load_versions

from .conftest import encode_raw


def _u8(raw: bytes) -> pa.Array:
    return pa.array(list(raw), type=pa.uint8())


def test_state_roundtrip_keeps_unknown_velocity():
    js = JointState(1.5, {"main": ChainState(("a", "b"), (0.1, 0.2), (None, 0.3))})
    assert decode_state(encode(js)) == js


def test_state_roundtrip_without_velocity():
    js = JointState(1.5, {"main": ChainState(("a",), (0.1,), None)})
    assert decode_state(encode(js)) == js


def test_state_reordered_by_name():
    js = JointState(0.0, {"main": ChainState(("b", "a"), (2.0, 1.0), None)})
    q = order_by_description(js.chains, {"main": ("a", "b")})
    assert q["main"].tolist() == [1.0, 2.0]


def test_state_missing_joint_rejected():
    js = JointState(0.0, {"main": ChainState(("a",), (1.0,), None)})
    with pytest.raises(ContractError, match="main.*b"):
        order_by_description(js.chains, {"main": ("a", "b")})


def test_unknown_joint_rejected():
    js = JointState(0.0, {"main": ChainState(("a", "z"), (1.0, 2.0), None)})
    with pytest.raises(ContractError, match="main.*z"):
        order_by_description(js.chains, {"main": ("a",)})


def test_extra_chain_rejected():
    js = JointState(0.0, {"main": ChainState(("a",), (1.0,), None), "x": ChainState(("a",), (1.0,), None)})
    with pytest.raises(ContractError, match="x"):
        order_by_description(js.chains, {"main": ("a",)})


def test_missing_chain_rejected():
    js = JointState(0.0, {"main": ChainState(("a",), (1.0,), None)})
    with pytest.raises(ContractError, match="other"):
        order_by_description(js.chains, {"main": ("a",), "other": ("a",)})


def test_target_ordered_by_name():
    sp = Setpoint(1, 0.1, {"main": ChainTarget(("b", "a"), (2.0, 1.0))})
    assert order_by_description(sp.chains, {"main": ("a", "b")})["main"].tolist() == [1.0, 2.0]


@pytest.mark.parametrize("raw", [b"", b"not json", b'{"reason": 3}', b"[1]"])
def test_malformed_estop_is_estop(raw):
    assert decode_estop(_u8(raw)) == "malformed_estop"


def test_estop_not_an_array_is_estop():
    assert decode_estop(None) == "malformed_estop"
    assert decode_estop(pa.array([1.5, 2.5])) == "malformed_estop"


def test_empty_object_estop_reason():
    assert decode_estop(_u8(b"{}")) == "estop"


def test_estop_reason_passed_through():
    assert decode_estop(_u8(b'{"reason": "operator"}')) == "operator"


def test_nonfinite_setpoint_rejected():
    raw = b'{"seq":1,"expires_in":0.1,"chains":{"main":{"names":["a"],"position":[NaN]}}}'
    with pytest.raises(ContractError):
        decode_setpoint(_u8(raw))


def test_huge_integer_is_a_contract_error_not_overflow():
    huge = b"1" + b"0" * 400
    raw = b'{"seq":1,"expires_in":0.1,"chains":{"main":{"names":["a"],"position":[' + huge + b']}}}'
    with pytest.raises(ContractError, match="finite"):
        decode_setpoint(_u8(raw))
    with pytest.raises(ContractError):
        decode_state(_u8(b'{"stamp":' + huge + b',"chains":{}}'))


@pytest.mark.parametrize("expires_in", [0, 0.0, -0.1, 1.0001, 100, 1e300])
def test_setpoint_expires_in_out_of_range_rejected(expires_in):
    with pytest.raises(ContractError, match="expires_in"):
        decode_setpoint(encode_raw({"seq": 1, "expires_in": expires_in,
                                    "chains": {"main": {"names": ["a"], "position": [0.0]}}}))


@pytest.mark.parametrize("raw", [b"Infinity", b"NaN", b"1" + b"0" * 400])
def test_setpoint_expires_in_not_finite_rejected(raw):
    with pytest.raises(ContractError, match="finite"):
        decode_setpoint(_u8(b'{"seq":1,"expires_in":' + raw + b',"chains":{}}'))


def test_setpoint_expires_in_bounds_accepted():
    for e in (1e-3, 0.1, SETPOINT_EXPIRY_MAX_S):
        sp = Setpoint(1, e, {"main": ChainTarget(("a",), (0.0,))})
        assert decode_setpoint(encode(sp)) == sp
    assert SETPOINT_EXPIRY_MAX_S == 1.0
    assert not valid_expires_in(True) and not valid_expires_in(10 ** 400) and valid_expires_in(1)


def test_setpoint_roundtrip():
    sp = Setpoint(3, 0.1, {"main": ChainTarget(("a", "b"), (0.1, -0.2))})
    assert decode_setpoint(encode(sp)) == sp


def test_setpoint_length_mismatch_rejected():
    with pytest.raises(ContractError, match="main"):
        decode_setpoint(encode_raw({"seq": 1, "expires_in": 0.1,
                                    "chains": {"main": {"names": ["a", "b"], "position": [0.0]}}}))


def test_setpoint_duplicate_joint_rejected():
    with pytest.raises(ContractError, match="a"):
        decode_setpoint(encode_raw({"seq": 1, "expires_in": 0.1,
                                    "chains": {"main": {"names": ["a", "a"], "position": [0.0, 1.0]}}}))


def test_setpoint_missing_key_rejected():
    with pytest.raises(ContractError, match="seq"):
        decode_setpoint(encode_raw({"expires_in": 0.1, "chains": {}}))


def test_state_unknown_key_rejected():
    with pytest.raises(ContractError, match="extra"):
        decode_state(encode_raw({"stamp": 0.0, "chains": {}, "extra": 1}))


def test_state_bad_json_rejected():
    with pytest.raises(ContractError):
        decode_state(_u8(b"\xff\xfe"))


def test_trajectory_roundtrip():
    tr = Trajectory("t1", "controller", 0.02, 0.5, {"main": ("a", "b")},
                    (TrajPoint(0.0, {"main": (0.0, 0.0)}), TrajPoint(1.0, {"main": (0.5, -0.5)})))
    assert decode_trajectory(encode(tr)) == tr


def test_trajectory_point_width_checked():
    raw = {"id": "t", "timing": "exact", "goal_tolerance": 0.02, "goal_time_tolerance": 0.5,
           "chains": {"main": ["a", "b"]}, "points": [{"t": 0.0, "chains": {"main": [0.0]}}]}
    with pytest.raises(ContractError, match="main"):
        decode_trajectory(encode_raw(raw))


def test_trajectory_timing_enum():
    raw = {"id": "t", "timing": "fast", "goal_tolerance": 0.02, "goal_time_tolerance": 0.5,
           "chains": {"main": ["a"]}, "points": []}
    with pytest.raises(ContractError, match="timing"):
        decode_trajectory(encode_raw(raw))


def test_trajectory_times_must_not_decrease():
    raw = {"id": "t", "timing": "exact", "goal_tolerance": 0.02, "goal_time_tolerance": 0.5,
           "chains": {"main": ["a"]},
           "points": [{"t": 1.0, "chains": {"main": [0.0]}}, {"t": 0.5, "chains": {"main": [0.0]}}]}
    with pytest.raises(ContractError, match="points"):
        decode_trajectory(encode_raw(raw))


def test_request_roundtrip_and_errors():
    assert decode_request(encode_raw({"id": "s1"})) == "s1"
    with pytest.raises(ContractError):
        decode_request(encode_raw({"id": 3}))
    with pytest.raises(ContractError):
        decode_request(_u8(b""))


def test_status_roundtrip():
    st = ArmStatus(1.0, "1.0", "trajectory", "controller", True,
                   EstopState("link_lost", "issued"), Ack("s", "confirmed"), Ack("r", "refused"),
                   ExecState("t1", "failed", "no_feedback"), "link_lost")
    assert decode_status(encode(st)) == st
    idle = ArmStatus(1.0, "1.0", "setpoint", None, False, None, None, None, None, None)
    assert decode_status(encode(idle)) == idle


def test_status_enum_checked():
    with pytest.raises(ContractError, match="state"):
        decode_status(encode_raw({"stamp": 0, "contract": "1.0", "mode": "setpoint", "timing": None, "enabled": True,
                                  "estop": None, "stop": {"id": "s", "state": "done"}, "release": None,
                                  "execution": None, "fault": None}))


def test_status_mode_checked():
    with pytest.raises(ContractError, match="mode"):
        decode_status(encode_raw({"stamp": 0, "contract": "1.0", "mode": "x", "timing": None, "enabled": True,
                                  "estop": None, "stop": None, "release": None, "execution": None, "fault": None}))


def test_defaults_are_the_agreed_values():
    d = DEFAULTS
    assert dataclasses.asdict(d) == dict(
        setpoint_expiry_s=0.1, stop_velocity=0.05, still_window_s=0.2, still_position_eps=0.002,
        stop_confirm_timeout_s=2.0, arrival_tolerance=0.02, arrival_settle_s=0.2, arrival_timeout_s=2.0,
        state_min_rate_hz=20.0, status_max_interval_s=0.2, upstream_lost_s=1.0, start_limit_tolerance=0.05, ee_timeout_s=5.0)
    assert CONTRACT_VERSION == "1.2"


def test_chain_spec_follows_description_order():
    from dora_moveit.description.arm import load_arm_description
    from pathlib import Path
    fixtures = Path(__file__).resolve().parents[1] / "description" / "fixtures"
    path = sorted(fixtures.glob("*.arm.yaml"))[0]
    desc = load_arm_description(path)
    spec = chain_spec(desc)
    assert list(spec) == [c.name for c in desc.chains]
    assert spec[desc.chains[0].name] == tuple(j.name for j in desc.chains[0].joints)


def test_versions_table_has_contract():
    v = load_versions()["arm_controller_contract"]
    assert v.version == (1, 2)
    assert v.fingerprint == fingerprint(ARM_CONTROLLER_FIELDS)


# ---------------------------------------------------------------- end effector (contract 1.1)

def _arrow(raw: bytes) -> pa.Array:
    return _u8(raw)


def _status() -> ArmStatus:
    return ArmStatus(1.0, "1.1", "setpoint", None, True, None, None, None, None, None)


def test_end_effector_command_round_trip():
    cmd = EndEffectorCommand("g1", 0.25, None)
    assert decode_end_effector(encode(cmd)) == cmd
    cmd = EndEffectorCommand("g2", 1, 0.5)
    assert decode_end_effector(encode(cmd)) == cmd


@pytest.mark.parametrize("raw, reason", [
    (b'{"id": "a", "position": 1.5, "effort": null}', "out_of_range"),
    (b'{"id": "a", "position": -0.1, "effort": null}', "out_of_range"),
    (b'{"id": "a", "position": NaN, "effort": null}', "not_finite"),
    (b'{"position": 0.5, "effort": null}', "format"),
    (b'{"id": "a", "position": 0.5, "effort": null, "speed": 1}', "format"),
    (b'{"id": 3, "position": 0.5, "effort": null}', "format"),
    (b"not json", "format"),
])
def test_decode_end_effector_refuses(raw, reason):
    with pytest.raises(EndEffectorRefused) as exc:
        decode_end_effector(_arrow(raw))
    assert exc.value.reason == reason


def test_decode_end_effector_refuses_bad_effort():
    for effort, reason in (("2.0", "out_of_range"), ("-1", "out_of_range"), ("Infinity", "not_finite")):
        with pytest.raises(EndEffectorRefused) as exc:
            decode_end_effector(_arrow(f'{{"id": "a", "position": 0.0, "effort": {effort}}}'.encode()))
        assert exc.value.reason == reason


def test_decode_end_effector_refuses_bool_position():
    with pytest.raises(EndEffectorRefused) as exc:
        decode_end_effector(_arrow(b'{"id": "a", "position": true, "effort": null}'))
    assert exc.value.reason == "format"


def test_end_effector_refused_is_a_contract_error():
    assert issubclass(EndEffectorRefused, ContractError)


def test_end_effector_id_is_best_effort():
    assert end_effector_id(_arrow(b'{"id": "x", "position": 9}')) == "x"
    assert end_effector_id(_arrow(b'{"id": 4}')) is None
    assert end_effector_id(_arrow(b"not json")) is None
    assert end_effector_id(None) is None
    # a non-finite command is refused, but it had a string id, which the refusal reports
    assert end_effector_id(_arrow(b'{"id":"n","position":NaN,"effort":null}')) == "n"
    assert end_effector_id(_arrow(b'{"id":"i","position":0.5,"effort":-Infinity}')) == "i"


def test_status_without_end_effector_encodes_as_in_1_0():
    st = _status()
    assert "end_effector" not in json.loads(bytes(encode(st).to_pylist()))
    # the bytes the 1.0 encoder gave for this status (every field set), unchanged
    st = ArmStatus(1.5, "1.0", "trajectory", "exact", True, EstopState("op", "issued"), Ack("s1", "confirmed"),
                   Ack("r1", "done"), ExecState("x1", "running", ""), "overtemp")
    assert bytes(encode(st).to_pylist()) == (
        b'{"stamp":1.5,"contract":"1.0","mode":"trajectory","timing":"exact","enabled":true,'
        b'"estop":{"reason":"op","state":"issued"},"stop":{"id":"s1","state":"confirmed"},'
        b'"release":{"id":"r1","state":"done"},"execution":{"id":"x1","state":"running","reason":""},'
        b'"fault":"overtemp"}')


def test_status_with_end_effector_round_trip():
    ee = EndEffectorState("gripper", 0.4, 0.0, "g1", "blocked", None)
    st = dataclasses.replace(_status(), end_effector=ee)
    assert decode_status(encode(st)).end_effector == ee
    idle = EndEffectorState("gripper", 0.5, None, None, "idle", None)
    st = dataclasses.replace(_status(), end_effector=idle)
    assert decode_status(encode(st)).end_effector == idle


def test_status_end_effector_is_validated():
    good = {"kind": "gripper", "position": 0.4, "target": None, "id": None, "state": "idle", "fault": None}
    base = json.loads(bytes(encode(_status()).to_pylist()))
    for patch in ({"state": "open"}, {"kind": "claw"}, {"extra": 1}, {"position": float("nan")},
                  {"position": True}, {"id": 3}, {"fault": 3}):
        raw = dict(base, end_effector=dict(good, **patch))
        data = json.dumps(raw).encode()
        with pytest.raises(ContractError):
            decode_status(_arrow(data))
    assert decode_status(_arrow(json.dumps(dict(base, end_effector=good)).encode())).end_effector is not None


def test_end_effector_fields_are_in_the_field_table():
    for f in ("end_effector.id", "end_effector.position", "end_effector.effort", "arm_status.end_effector",
              "arm_status.end_effector.kind", "arm_status.end_effector.position", "arm_status.end_effector.target",
              "arm_status.end_effector.id", "arm_status.end_effector.state", "arm_status.end_effector.fault"):
        assert f in ARM_CONTROLLER_FIELDS


def test_contract_version_is_1_2():
    assert CONTRACT_VERSION == "1.2" and DEFAULTS.ee_timeout_s == 5.0


# ---------------------------------------------------------------- source stamps (contract 1.2)

_CHAINS = {"main": ChainState(("j1", "j2"), (0.1, 0.2), (0.0, None))}
_STAMP = SourceStamp(7, 123_456_789, "inst-1", "boot-1")
_GROUP = {"seq": 7, "stamp_mono_ns": 123_456_789, "source_instance": "inst-1", "boot_id": "boot-1"}


def _json(msg) -> dict:
    return json.loads(bytes(encode(msg).to_pylist()))


def _state_raw(**extra) -> bytes:
    d = _json(JointState(1.5, _CHAINS))
    d.update(extra)
    return json.dumps(d).encode()


def _status_raw(stop=None, **extra) -> bytes:
    d = _json(ArmStatus(2.5, "1.2", "setpoint", None, True, None, None, None, None, None))
    d["stop"] = stop
    d.update(extra)
    return json.dumps(d).encode()


def test_stamped_state_round_trips():
    d = _json(JointState(1.5, _CHAINS, _STAMP))
    assert {k: d[k] for k in _GROUP} == _GROUP and "stamp_uncertainty_ns" not in d
    assert decode_state(encode(JointState(1.5, _CHAINS, _STAMP))) == JointState(1.5, _CHAINS, _STAMP)
    withu = SourceStamp(7, 123_456_789, "inst-1", "boot-1", 5)
    assert _json(JointState(1.5, _CHAINS, withu))["stamp_uncertainty_ns"] == 5
    assert decode_state(encode(JointState(1.5, _CHAINS, withu))).source == withu


def test_stamped_status_round_trips():
    st = ArmStatus(2.5, "1.2", "setpoint", None, True, None, Ack("s", "issued", 10), None, None, None,
                   source=SourceStamp(3, 9, "i", "b", 4))
    d = _json(st)
    assert d["stop"] == {"id": "s", "state": "issued", "stamp_mono_ns": 10} and d["stamp_uncertainty_ns"] == 4
    assert decode_status(encode(st)) == st


def test_unstamped_messages_encode_as_in_1_1():
    assert bytes(encode(JointState(1.5, _CHAINS)).to_pylist()) == (
        b'{"stamp":1.5,"chains":{"main":{"names":["j1","j2"],"position":[0.1,0.2],"velocity":[0.0,null]}}}')
    st = ArmStatus(2.5, "1.2", "setpoint", None, True, None, Ack("s", "issued"), None, None, None)
    assert bytes(encode(st).to_pylist()) == (
        b'{"stamp":2.5,"contract":"1.2","mode":"setpoint","timing":null,"enabled":true,"estop":null,'
        b'"stop":{"id":"s","state":"issued"},"release":null,"execution":null,"fault":null}')


_ALL_BUT = [{k: v for k, v in _GROUP.items() if k != gone} for gone in _GROUP]
_ALONE = [{k: v} for k, v in _GROUP.items()]
_PARTIAL = _ALL_BUT + _ALONE + [{"stamp_uncertainty_ns": 5}]


@pytest.mark.parametrize("extra", _PARTIAL)
@pytest.mark.parametrize("which", ["state", "status"])
def test_source_group_is_all_or_nothing(which, extra):
    raw = _state_raw(**extra) if which == "state" else _status_raw(**extra)
    with pytest.raises(ContractError):
        (decode_state if which == "state" else decode_status)(_u8(raw))


@pytest.mark.parametrize("which", ["state", "status"])
def test_full_group_without_uncertainty_decodes(which):
    raw = _state_raw(**_GROUP) if which == "state" else _status_raw(**_GROUP)
    msg = (decode_state if which == "state" else decode_status)(_u8(raw))
    assert msg.source == SourceStamp(7, 123_456_789, "inst-1", "boot-1", 0)


_BAD_VALUES = [
    ("seq", 0), ("seq", -1), ("seq", True), ("seq", 1.0), ("seq", 2**64),
    ("stamp_mono_ns", -1), ("stamp_mono_ns", 1.5), ("stamp_mono_ns", "5"), ("stamp_mono_ns", True),
    ("stamp_mono_ns", 2**64), ("stamp_uncertainty_ns", -1), ("stamp_uncertainty_ns", 0.5),
    ("source_instance", ""), ("source_instance", "a" * 129), ("source_instance", "a b"), ("source_instance", 5),
    ("boot_id", ""), ("boot_id", "a" * 129), ("boot_id", "x/y"),
]


@pytest.mark.parametrize("key,value", _BAD_VALUES)
@pytest.mark.parametrize("which", ["state", "status"])
def test_source_values_are_checked(which, key, value):
    group = dict(_GROUP, **{key: value})
    raw = _state_raw(**group) if which == "state" else _status_raw(**group)
    with pytest.raises(ContractError):
        (decode_state if which == "state" else decode_status)(_u8(raw))


def test_source_value_limits_are_accepted():
    group = dict(_GROUP, seq=1, stamp_mono_ns=U64_MAX, source_instance="a" * 128, boot_id="A_z.0:-",
                 stamp_uncertainty_ns=U64_MAX)
    assert decode_state(_u8(_state_raw(**group))).source.seq == 1
    assert decode_status(_u8(_status_raw(**group))).source.uncertainty_ns == U64_MAX


def test_stop_stamp_rules():
    with pytest.raises(ContractError):  # stamped status, stop without a stamp
        decode_status(_u8(_status_raw({"id": "s", "state": "issued"}, **_GROUP)))
    with pytest.raises(ContractError):  # unstamped status, stop with a stamp
        decode_status(_u8(_status_raw({"id": "s", "state": "issued", "stamp_mono_ns": 10})))
    with pytest.raises(ContractError):  # release never carries one
        decode_status(_u8(_status_raw(None, release={"id": "r", "state": "done", "stamp_mono_ns": 10}, **_GROUP)))
    with pytest.raises(ContractError):  # a bad stop stamp
        decode_status(_u8(_status_raw({"id": "s", "state": "issued", "stamp_mono_ns": -1}, **_GROUP)))
    st = decode_status(_u8(_status_raw({"id": "s", "state": "issued", "stamp_mono_ns": 10}, **_GROUP)))
    assert st.stop == Ack("s", "issued", 10)
    assert decode_status(_u8(_status_raw(None, **_GROUP))).stop is None


def test_source_fields_are_in_the_field_table():
    for port in ("arm_joint_state", "arm_status"):
        for f in ("seq", "stamp_mono_ns", "source_instance", "boot_id", "stamp_uncertainty_ns"):
            assert f"{port}.{f}" in ARM_CONTROLLER_FIELDS
    assert "arm_status.stop.stamp_mono_ns" in ARM_CONTROLLER_FIELDS
