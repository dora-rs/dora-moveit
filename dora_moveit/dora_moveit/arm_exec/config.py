"""The ``ARM_EXEC_CONFIG`` file: managed mode's settings (docs/ARM_API.md, "Managed mode (arm-exec/2)").

Every key is required and none has a default in code: the two TTLs are the user's safety values. Errors name the
key and never carry the token; the dataclass ``repr`` hides it.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

from dora_moveit.arm_exec import ARM_EXEC_CONFIG_ENV, MAX_TOKEN, PROTOCOL
from dora_moveit.arm_exec.codec import _ID_RE, U32_MAX, WireError, parse_strict, u64

KEYS = ("protocol", "port", "token", "robot_id", "resources", "simulated", "max_pending", "max_motions",
        "health_max_ttl_ns", "lease_max_ttl_ns")
RESOURCE_SETS = (["arm", "gripper"], ["arm"])
MIN_MOTIONS = 32
MIN_PENDING = 3  # Ruling B18: the latest revoke and the latest rearm attempt are never evicted, a retire needs a third


@dataclass(frozen=True)
class ArmExecConfig:
    protocol: str
    port: int
    token: str = field(repr=False)
    robot_id: str
    resources: List[str]
    simulated: bool
    max_pending: int
    max_motions: int
    health_max_ttl_ns: int
    lease_max_ttl_ns: int


def _fail(key: str, why: str) -> ValueError:
    return ValueError(f"{ARM_EXEC_CONFIG_ENV}: {key}: {why}")


def _int(data: dict, key: str, low: int, high: Optional[int] = None) -> int:
    v = data[key]
    if isinstance(v, bool) or not isinstance(v, int):
        raise _fail(key, "expected an integer")
    if v < low or (high is not None and v > high):
        raise _fail(key, f"expected an integer {low}..{high}" if high is not None else f"expected an integer >= {low}")
    return v


def _ttl(data: dict, key: str) -> int:
    try:
        n = u64(data[key])
    except WireError:
        raise _fail(key, "expected a canonical u64 decimal string") from None
    if n < 1:
        raise _fail(key, "expected a value >= 1")
    return n


def load_arm_exec_config(path: Path, operator_port: int, app_port: Optional[int],
                         api_resources: List[str]) -> ArmExecConfig:
    """Read and check the file; a ValueError names the key that is wrong (never the token's value)."""
    try:
        data: Any = parse_strict(Path(path).read_bytes())
    except (OSError, WireError, ValueError) as exc:
        raise ValueError(f"{ARM_EXEC_CONFIG_ENV}: cannot read the file as strict JSON: {type(exc).__name__}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{ARM_EXEC_CONFIG_ENV}: expected a JSON object")
    for key in KEYS:
        if key not in data:
            raise _fail(key, "missing")
    for key in data:
        if key not in KEYS:
            raise _fail(str(key)[:64], "unknown key")

    if data["protocol"] != PROTOCOL:
        raise _fail("protocol", f"expected {PROTOCOL!r}")
    port = _int(data, "port", 1, 65535)
    token = data["token"]
    if not isinstance(token, str) or not 1 <= len(token.encode("utf-8", "surrogatepass")) <= MAX_TOKEN:
        raise _fail("token", f"expected a string of 1..{MAX_TOKEN} bytes")
    robot_id = data["robot_id"]
    if not isinstance(robot_id, str) or _ID_RE.fullmatch(robot_id) is None:
        raise _fail("robot_id", "expected 1-128 characters of [A-Za-z0-9_.:-]")
    resources = data["resources"]
    if resources not in RESOURCE_SETS:
        raise _fail("resources", 'expected ["arm", "gripper"] or ["arm"]')
    if not isinstance(data["simulated"], bool):
        raise _fail("simulated", "expected true or false")
    max_pending = _int(data, "max_pending", MIN_PENDING)
    max_motions = _int(data, "max_motions", MIN_MOTIONS, U32_MAX)  # Describe.max_motions is a u32
    health = _ttl(data, "health_max_ttl_ns")
    lease = _ttl(data, "lease_max_ttl_ns")

    if app_port is not None:
        raise _fail("ARM_API_APP_PORT", "managed mode needs the arm_api app port off (ARM_API_APP_PORT=off)")
    if port == operator_port:
        raise _fail("port", f"equals the arm_api operator port {operator_port}")
    if resources != list(api_resources):
        raise _fail("resources", f"{resources} differs from the arm_api capabilities' {list(api_resources)}")
    return ArmExecConfig(PROTOCOL, port, token, robot_id, list(resources), data["simulated"], max_pending,
                         max_motions, health, lease)
