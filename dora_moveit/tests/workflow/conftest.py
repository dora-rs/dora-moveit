import json

import pyarrow as pa
import pytest

from ..conftest import arm_state_event, zero_state


def decode(value) -> dict:
    return json.loads(bytes(value.to_pylist()).decode("utf-8"))


def gate_status_event(latched=False, stop=None, last_drop=None, adapter=True) -> dict:
    """A gate_status message as the safety gate sends it; ``stop`` is the adapter's {"id", "state"} or None."""
    adapter_json = None
    if adapter:
        adapter_json = {"stamp": 0.0, "contract": "1.0", "mode": "setpoint", "timing": None, "enabled": True,
                        "estop": None, "stop": stop, "release": None, "execution": None, "fault": None}
    msg = {"stamp": 0.0, "mode": "local", "latched": latched, "latch_reason": "x" if latched else None,
           "dropped": 0, "last_drop": last_drop, "adapter": adapter_json}
    return {"type": "INPUT", "id": "gate_status",
            "value": pa.array(list(json.dumps(msg).encode("utf-8")), type=pa.uint8())}


class ScriptedNode:
    """A dora node stand-in: hands out queued events; ``reply`` scripts events to queue after a send_output."""

    def __init__(self, events=()):
        self.events = list(events)
        self.sent = []  # (output_id, value)
        self.sent_metadata = []  # the metadata of each send, in step with ``sent`` ({} when none was given)
        self.reply = None  # callable(output_id, value) -> list of events

    def next(self, timeout=0.1):
        return self.events.pop(0) if self.events else None

    def send_output(self, output_id, value, metadata=None):
        self.sent.append((output_id, value))
        self.sent_metadata.append(dict(metadata or {}))
        if self.reply is not None:
            self.events.extend(self.reply(output_id, value) or [])

    def sent_on(self, port):
        return [decode(v) for p, v in self.sent if p == port]


class MG:
    def __init__(self, mg, node, spec):
        self.mg, self.node, self.spec = mg, node, spec


@pytest.fixture
def mg_fake_node(ref_arm_description_env):
    """A MoveGroup on the reference arm description, connected through a ScriptedNode that sent one arm_joint_state."""
    from dora_moveit.workflow.move_group import MoveGroup

    spec = ref_arm_description_env
    node = ScriptedNode([arm_state_event(zero_state(spec))])
    return MG(MoveGroup("arm", node=node), node, spec)
