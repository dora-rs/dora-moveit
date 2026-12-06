"""stop_request and estop_request from an app to the gate: optional cancel_through."""

import json

import pyarrow as pa
import pytest

from dora_moveit.controller.messages import MALFORMED_ESTOP, ContractError
from dora_moveit.safety.request_messages import (
    decode_estop_request,
    decode_stop_request,
    encode_estop_request,
    encode_stop_request,
)


def _raw(obj) -> pa.Array:
    data = obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")
    return pa.array(list(data), type=pa.uint8())


def _json(value) -> dict:
    return json.loads(bytes(value.to_pylist()).decode("utf-8"))


def test_stop_request_round_trip():
    assert _json(encode_stop_request("s1")) == {"id": "s1"}
    assert decode_stop_request(encode_stop_request("s1")) == ("s1", None)
    assert _json(encode_stop_request("s1", 7)) == {"id": "s1", "cancel_through": 7}
    assert decode_stop_request(encode_stop_request("s1", 7)) == ("s1", 7)
    assert decode_stop_request(encode_stop_request("s1", 0)) == ("s1", 0)


@pytest.mark.parametrize("bad", ["5", -1, True, 1.5])
def test_stop_request_bad_cancel_through_raises(bad):
    with pytest.raises(ContractError, match="cancel_through"):
        decode_stop_request(_raw({"id": "s1", "cancel_through": bad}))


def test_stop_request_unknown_key_or_bad_id_raises():
    with pytest.raises(ContractError, match="unknown key"):
        decode_stop_request(_raw({"id": "s1", "extra": 1}))
    with pytest.raises(ContractError):
        decode_stop_request(_raw({"cancel_through": 3}))
    with pytest.raises(ContractError):
        decode_stop_request(_raw(b"not json"))


def test_estop_request_round_trip():
    assert _json(encode_estop_request("x")) == {"reason": "x"}
    assert decode_estop_request(encode_estop_request("x")) == ("x", None)
    assert _json(encode_estop_request("x", 7)) == {"reason": "x", "cancel_through": 7}
    assert decode_estop_request(encode_estop_request("x", 7)) == ("x", 7)


def test_estop_request_decoding():
    assert decode_estop_request(_raw({"reason": "x", "cancel_through": 7})) == ("x", 7)
    assert decode_estop_request(_raw({"reason": "x"})) == ("x", None)
    assert decode_estop_request(_raw({"cancel_through": 7})) == ("estop", 7)  # no reason: the default, as today


@pytest.mark.parametrize("bad", [
    {"reason": "x", "cancel_through": "5"},
    {"reason": "x", "cancel_through": -1},
    {"reason": "x", "cancel_through": True},
    {"reason": "x", "cancel_through": 1.5},
    {"reason": "x", "extra": 1},
    {"reason": 3, "cancel_through": 7},
    b"not json",
    b"[1, 2]",
])
def test_malformed_estop_request_is_still_an_estop(bad):
    assert decode_estop_request(_raw(bad)) == (MALFORMED_ESTOP, None)


def test_stop_request_null_cancel_through_is_absent():
    assert decode_stop_request(_raw({"id": "s1", "cancel_through": None})) == ("s1", None)


def test_estop_request_null_cancel_through_is_absent():
    assert decode_estop_request(_raw({"reason": "x", "cancel_through": None})) == ("x", None)
    assert decode_estop_request(_raw({"cancel_through": None})) == ("estop", None)
