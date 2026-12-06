"""Gripper end to end: open, close, estop, a refused command, release, open again; the results go to a JSON file.

Environment: ``GRIPPER_RESULT`` (the file to write).
"""

import json
import os
import sys
import traceback
from pathlib import Path

from dora import Node

from dora_moveit.workflow.move_group import MoveGroup


def main() -> int:
    out = Path(os.environ["GRIPPER_RESULT"])
    result = {}
    try:
        mg = MoveGroup("arm", node=Node())
        result["open"] = mg.open_gripper()
        result["close"] = mg.close_gripper()
        mg.estop("gripper_probe")
        result["while_latched"] = mg.set_gripper(1.0)
        result["last_error"] = mg.last_error
        result["release"] = mg.release()
        result["open_again"] = mg.open_gripper()
        mg.shutdown()
        code = 0
    except Exception as exc:  # noqa: BLE001 - recorded for the test
        result["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        code = 1
    tmp = out.with_name(out.name + ".tmp")  # the test polls for the file: it appears whole or not at all
    tmp.write_text(json.dumps(result), encoding="utf-8")
    os.replace(tmp, out)
    return code


if __name__ == "__main__":
    sys.exit(main())
