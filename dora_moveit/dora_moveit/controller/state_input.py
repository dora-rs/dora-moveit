"""Reading the arm's joint state (``arm_joint_state``, docs/ARM_CONTROLLER_CONTRACT.md) in the core's nodes.

Joint names and the chain order come from the arm description (ROBOT_DESCRIPTION). A message whose chains or
joints do not match the description is refused as a whole; nothing is matched by position. Without a
description a node can still start (ROBOT_CONFIG_MODULE), but it cannot read the joint state: every message is
refused with a message that says why.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from dora_moveit.controller.messages import ContractError, chain_spec, decode_state, order_by_description

DESCRIPTION_ENV = "ROBOT_DESCRIPTION"


def missing_description_message(who: str, env: Mapping[str, str] = os.environ) -> str:
    """The error a node gives when it needs ROBOT_DESCRIPTION (same text as the executor's)."""
    hint = " (only ROBOT_CONFIG_MODULE is set)" if env.get("ROBOT_CONFIG_MODULE") else ""
    return (f"[{who}] from A2 {who} needs an arm description ({DESCRIPTION_ENV}){hint}: "
            f"joints are addressed by name; see docs/ARM_CONTROLLER_CONTRACT.md")


def description_from_env(env: Mapping[str, str] = os.environ):
    """The arm description named by ROBOT_DESCRIPTION, or None when it is not set."""
    path = env.get(DESCRIPTION_ENV)
    if not path:
        return None
    from dora_moveit.description.arm import load_arm_description

    try:
        return load_arm_description(Path(path))
    except (OSError, ValueError) as e:
        raise RuntimeError(f"Cannot load arm description {path}: {e}") from e


def require_description(who: str, env: Mapping[str, str] = os.environ):
    """The arm description named by ROBOT_DESCRIPTION; RuntimeError when it is not set."""
    desc = description_from_env(env)
    if desc is None:
        raise RuntimeError(missing_description_message(who, env))
    return desc


class StateInput:
    """Decodes ``arm_joint_state`` messages into positions per chain, in the description's joint order.

    ``read`` returns None for a refused message and keeps the reason in ``last_error``; it prints a refusal once
    per distinct reason, so a stream of bad messages (20 Hz and more) does not flood the log.
    """

    def __init__(self, spec: Optional[Dict[str, Tuple[str, ...]]], who: str):
        self.spec = spec
        self.who = who
        self.last_error: Optional[str] = None

    @classmethod
    def from_description(cls, desc, who: str) -> "StateInput":
        return cls(None if desc is None else chain_spec(desc), who)

    def _refuse(self, error: str) -> None:
        if error != self.last_error:
            print(f"[{self.who}] joint state refused: {error}")
        self.last_error = error

    def read(self, value) -> Optional[Dict[str, np.ndarray]]:
        if self.spec is None:
            self._refuse(f"reading arm_joint_state needs an arm description ({DESCRIPTION_ENV}); "
                         f"joints are addressed by name")
            return None
        try:
            positions = order_by_description(decode_state(value).chains, self.spec)
        except ContractError as e:
            self._refuse(str(e))
            return None
        self.last_error = None
        return positions
