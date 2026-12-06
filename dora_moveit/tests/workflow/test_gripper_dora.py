"""A gripper end to end: MoveGroup, the safety gate and the reference adapter's fake gripper in a real dataflow."""

import json
import signal
import subprocess
import time
from pathlib import Path

import pytest

from dora_moveit.conformance import REF_ARM_PACKAGE
from dora_moveit.conformance.arm_l1.run import dora_env, find_dora
from dora_moveit.description.package import load_package
from dora_moveit.render.render import FlowRequest, render_flow, write_rendered

RUN_BUDGET_S = 120.0
APP_PACKAGE = Path(__file__).resolve().parent.parent / "fixtures" / "gripper_app_package"


def _dora_1_1() -> bool:
    env = dora_env()
    dora = find_dora(env)
    if dora is None:
        return False
    try:
        out = subprocess.run([dora, "--version"], capture_output=True, text=True, env=env, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    parts = out.split()
    return len(parts) >= 2 and parts[-1].startswith("1.1.")


@pytest.mark.dora
@pytest.mark.skipif(not _dora_1_1(), reason="needs dora 1.1.x")
def test_gripper_through_move_group_gate_and_adapter(tmp_path):
    packages = [load_package(REF_ARM_PACKAGE), load_package(APP_PACKAGE)]
    ws = tmp_path / "ws"
    rendered = render_flow(packages, FlowRequest(adapter="ref_fake", app="gripper_probe", name="gripper"), ws)
    flow = write_rendered(rendered, ws)
    env = dora_env()
    log = (tmp_path / "dora.log").open("w")
    result_file = flow.parent / "result.json"
    # the backbone nodes run on timers, so the dataflow does not end by itself: stop it once the app has written
    proc = subprocess.Popen([find_dora(env), "run", str(flow)], cwd=flow.parent, env=env, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.time() + RUN_BUDGET_S
        while not result_file.exists() and proc.poll() is None and time.time() < deadline:
            time.sleep(0.5)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log.close()
    assert result_file.exists(), (tmp_path / "dora.log").read_text()
    result = json.loads(result_file.read_text())
    assert result == {"open": "reached", "close": "reached", "while_latched": "refused",
                      "last_error": "end_effector_dropped:estop_latched", "release": True,
                      "open_again": "reached"}, (tmp_path / "dora.log").read_text()
