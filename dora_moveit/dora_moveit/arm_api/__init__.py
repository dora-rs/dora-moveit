"""arm_api 1.0: a neutral local command interface for one arm (docs/ARM_API.md).

This module holds the protocol constants and environment variable names; it imports only the standard library
so a stand-alone client may mirror it.
"""

from pathlib import Path

API_NAME = "arm_api"
API_VERSION = "1.0"
WIRE_MAJOR = 1

DEFAULT_OPERATOR_PORT = 9988
DEFAULT_APP_PORT = 9989

OPERATOR_PORT_ENV = "ARM_API_OPERATOR_PORT"
APP_PORT_ENV = "ARM_API_APP_PORT"
WORKSPACE_ENV = "ARM_COMMAND_WORKSPACE"
MOTION_TIMEOUT_ENV = "ARM_COMMAND_MOTION_TIMEOUT_S"
END_EFFECTOR_ENV = "DORA_MOVEIT_END_EFFECTOR"
ARRIVAL_TOLERANCE_ENV = "ARRIVAL_TOLERANCE"
MANAGED_REASON = "managed by arm-exec/2"

MAX_RELATIVE_STEP_M = 0.10
STALE_S = 2.0
DEFAULT_MOTION_TIMEOUT_S = 30.0
HISTORY_SIZE = 32
MAX_DATAGRAM = 4096

ARM_COMMAND_PACKAGE = Path(__file__).resolve().parent / "arm_command_package"
