"""arm-exec/2: token-authenticated loopback UDP protocol for managing an arm."""

PROTOCOL = "arm-exec/2"
MAX_DATAGRAM = 65507
MAX_DEPTH = 64
MAX_TOKEN = 8192
MAX_PER_TICK = 32
ARRIVAL_CONFIRM_S = 0.5
EVIDENCE_HISTORY_S = 30.0
ARM_EXEC_CONFIG_ENV = "ARM_EXEC_CONFIG"

from pathlib import Path as _Path

_CONTRACTS = _Path(__file__).resolve().parent.parent / "contracts"
SCHEMA_PATH = _CONTRACTS / "arm_exec_v2.schema.json"
VECTORS_PATH = _CONTRACTS / "test_vectors" / "arm_exec_v2.json"
