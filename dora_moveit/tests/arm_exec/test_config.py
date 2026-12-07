import json

import pytest

from dora_moveit.arm_exec.config import ArmExecConfig, load_arm_exec_config

TOKEN = "synthetic-token-not-a-secret-0123"
GOOD = {
    "protocol": "arm-exec/2",
    "port": 41001,
    "token": TOKEN,
    "robot_id": "robot_1",
    "resources": ["arm"],
    "simulated": True,
    "max_pending": 8,
    "max_motions": 32,
    "health_max_ttl_ns": "7000000",  # synthetic
    "lease_max_ttl_ns": "9000000",  # synthetic
}
OPERATOR = 41000


def write(tmp_path, data, raw=None):
    p = tmp_path / "arm_exec.json"
    p.write_bytes(raw if raw is not None else json.dumps(data).encode("utf-8"))
    return p


def load(tmp_path, data=None, operator=OPERATOR, app=None, api=("arm",), raw=None, **changes):
    data = dict(GOOD if data is None else data)
    data.update(changes)
    return load_arm_exec_config(write(tmp_path, data, raw), operator, app, list(api))


def test_good_config(tmp_path):
    cfg = load(tmp_path)
    assert isinstance(cfg, ArmExecConfig)
    assert (cfg.protocol, cfg.port, cfg.token, cfg.robot_id) == ("arm-exec/2", 41001, TOKEN, "robot_1")
    assert (cfg.resources, cfg.simulated, cfg.max_pending, cfg.max_motions) == (["arm"], True, 8, 32)
    assert (cfg.health_max_ttl_ns, cfg.lease_max_ttl_ns) == (7000000, 9000000)


def test_gripper_resources(tmp_path):
    cfg = load(tmp_path, api=("arm", "gripper"), resources=["arm", "gripper"])
    assert cfg.resources == ["arm", "gripper"]


def test_repr_hides_the_token(tmp_path):
    cfg = load(tmp_path)
    assert TOKEN not in repr(cfg) and TOKEN not in str(cfg)


@pytest.mark.parametrize("key", list(GOOD))
def test_each_missing_key_is_refused_with_the_key_named(tmp_path, key):
    data = {k: v for k, v in GOOD.items() if k != key}
    with pytest.raises(ValueError, match=key) as e:
        load(tmp_path, data)
    assert TOKEN not in str(e.value)


def test_extra_key_is_refused(tmp_path):
    with pytest.raises(ValueError, match="extra_key") as e:
        load(tmp_path, extra_key=1)
    assert TOKEN not in str(e.value)


BAD = [
    ("protocol", "arm-exec/1"), ("protocol", 2),
    ("port", 0), ("port", 65536), ("port", "41001"), ("port", True), ("port", 1.5),
    ("token", ""), ("token", 5), ("token", "x" * 8193), ("token", "é" * 4097),
    ("robot_id", ""), ("robot_id", "a b"), ("robot_id", "x" * 129), ("robot_id", 3),
    ("resources", ["gripper"]), ("resources", ["gripper", "arm"]), ("resources", "arm"), ("resources", []),
    ("simulated", 1), ("simulated", "true"),
    ("max_pending", 0), ("max_pending", 2), ("max_pending", "8"), ("max_pending", False),
    ("max_motions", 31), ("max_motions", 32.5), ("max_motions", "32"), ("max_motions", 4294967296),
    ("health_max_ttl_ns", "0"), ("health_max_ttl_ns", 5), ("health_max_ttl_ns", "07"),
    ("health_max_ttl_ns", "18446744073709551616"),
    ("lease_max_ttl_ns", "0"), ("lease_max_ttl_ns", 5), ("lease_max_ttl_ns", "-1"),
]


@pytest.mark.parametrize("key,value", BAD)
def test_bad_values_are_refused_with_the_key_named(tmp_path, key, value):
    with pytest.raises(ValueError, match=key) as e:
        load(tmp_path, **{key: value})
    assert TOKEN not in str(e.value)


def test_max_pending_of_three_is_the_least_accepted(tmp_path):
    """Ruling B18: the latest revoke and the latest rearm attempt are never evicted, so a retire needs a third."""
    assert load(tmp_path, max_pending=3).max_pending == 3


def test_max_motions_is_at_most_the_u32_describe_reports(tmp_path):
    """M4: ``Describe.max_motions`` is a u32, so a larger value would make every describe reply schema-invalid."""
    assert load(tmp_path, max_motions=4294967295).max_motions == 4294967295


def test_token_of_8192_bytes_is_accepted(tmp_path):
    assert load(tmp_path, token="x" * 8192).token == "x" * 8192


def test_a_bad_token_never_echoes_in_the_error(tmp_path):
    secret = "x" * 8193
    with pytest.raises(ValueError) as e:
        load(tmp_path, token=secret)
    assert "token" in str(e.value) and "xxxxxxxx" not in str(e.value)


def test_port_equal_to_the_operator_port(tmp_path):
    with pytest.raises(ValueError, match="port"):
        load(tmp_path, port=OPERATOR)


def test_app_port_must_be_off(tmp_path):
    with pytest.raises(ValueError, match="ARM_API_APP_PORT"):
        load(tmp_path, app=41002)


def test_resources_must_equal_capabilities(tmp_path):
    with pytest.raises(ValueError, match="resources"):
        load(tmp_path, api=("arm", "gripper"))
    with pytest.raises(ValueError, match="resources"):
        load(tmp_path, api=("arm",), resources=["arm", "gripper"])


@pytest.mark.parametrize("raw", [
    b"not json", b"[]", b'{"port": 1, "port": 2}', b'{"port": NaN}', b"\xff\xfe",
    json.dumps(GOOD).encode()[:-1],
])
def test_malformed_file_is_refused(tmp_path, raw):
    with pytest.raises(ValueError, match="ARM_EXEC_CONFIG") as e:
        load_arm_exec_config(write(tmp_path, None, raw), OPERATOR, None, ["arm"])
    assert TOKEN not in str(e.value)


def test_missing_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="ARM_EXEC_CONFIG"):
        load_arm_exec_config(tmp_path / "absent.json", OPERATOR, None, ["arm"])
