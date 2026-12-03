"""The real selftest: dora dataflows against every good and bad reference stand-in (several minutes)."""

import subprocess

import pytest

from arm_l1 import selftest
from arm_l1.run import dora_env, find_dora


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
def test_selftest_catches_every_bad_stand_in(tmp_path):
    assert selftest.main(["--work", str(tmp_path)]) == 0
