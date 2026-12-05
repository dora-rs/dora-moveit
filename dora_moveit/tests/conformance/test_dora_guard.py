import json
import os
import signal
import subprocess
import sys
import time

import pytest

from dora_moveit.conformance._dora_guard import GUARD_PATH, guarded

from .signal_stub import signals, stub_cmd

LINUX = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux only")


def _wait_for(tmp_path, what, timeout=10):
    deadline = time.monotonic() + timeout
    while what not in signals(tmp_path):
        assert time.monotonic() < deadline, f"stub child never logged {what!r}: {signals(tmp_path)}"
        time.sleep(0.02)


def _start_guard(tmp_path, mode="graceful", **kw):
    """The guard around the stub child, in its own session so no signal reaches the test process."""
    guard = subprocess.Popen(guarded(stub_cmd(tmp_path, mode)), start_new_session=True, **kw)
    _wait_for(tmp_path, "ready")
    return guard


def test_guarded_command_line():
    assert guarded(["dora", "run", "x.yml"]) == [sys.executable, "-I", str(GUARD_PATH), "--", "dora", "run", "x.yml"]
    assert GUARD_PATH.is_file()


@pytest.mark.parametrize("second", [signal.SIGINT, signal.SIGTERM])
def test_two_signals_reach_the_child_once(tmp_path, second):
    guard = _start_guard(tmp_path)
    guard.send_signal(signal.SIGINT)
    time.sleep(0.1)
    guard.send_signal(second)
    assert guard.wait(timeout=10) == 0
    assert signals(tmp_path) == ["ready", "INT", "exit"]


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_first_signal_may_be_sigterm_or_sighup(tmp_path, sig):
    guard = _start_guard(tmp_path)
    guard.send_signal(sig)
    assert guard.wait(timeout=10) == 0
    assert signals(tmp_path) == ["ready", "INT", "exit"]


@pytest.mark.parametrize("body,expected", [
    ("import sys; sys.exit(0)", 0),
    ("import sys; sys.exit(3)", 3),
    ("import os, signal; os.kill(os.getpid(), signal.SIGTERM)", -signal.SIGTERM),
    ("import os, signal; os.kill(os.getpid(), signal.SIGKILL)", -signal.SIGKILL),
])
def test_exit_status_passes_through(body, expected):
    guard = subprocess.Popen(guarded([sys.executable, "-c", body]), start_new_session=True)
    assert guard.wait(timeout=10) == expected


def test_guard_signalled_before_the_child_starts_does_not_start_it(tmp_path):
    guard = subprocess.Popen(guarded(stub_cmd(tmp_path, "graceful")), start_new_session=True,
                             preexec_fn=lambda: (signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT}),
                                                 os.kill(os.getpid(), signal.SIGINT)))  # pending across exec
    assert guard.wait(timeout=10) == 128 + signal.SIGINT
    time.sleep(1)
    assert not (tmp_path / "signals.txt").exists()


def test_guarded_is_the_plain_command_without_pthread_sigmask(monkeypatch):
    monkeypatch.delattr(signal, "pthread_sigmask")
    assert guarded(["dora", "run", "x.yml"]) == ["dora", "run", "x.yml"]


def test_guard_ignores_pythonpath(tmp_path):
    evil = tmp_path / "evil"
    evil.mkdir()
    (evil / "subprocess.py").write_text("raise SystemExit(99)\n")
    guard = subprocess.Popen(guarded([sys.executable, "-c", "import sys; sys.exit(0)"]), start_new_session=True,
                             env={**os.environ, "PYTHONPATH": str(evil)})
    assert guard.wait(timeout=10) == 0


def test_arguments_pass_verbatim():
    code = "import sys, json; print(json.dumps(sys.argv[1:]))"
    out = subprocess.run(guarded([sys.executable, "-c", code, "--", "--stop-after", "5s", "-x"]),
                         stdout=subprocess.PIPE, text=True, timeout=10, start_new_session=True)
    assert json.loads(out.stdout) == ["--", "--stop-after", "5s", "-x"]


@LINUX
def test_child_gets_sigint_when_the_guard_is_killed(tmp_path):
    guard = _start_guard(tmp_path)
    guard.kill()
    guard.wait()
    deadline = time.monotonic() + 5
    while "exit" not in signals(tmp_path) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert signals(tmp_path) == ["ready", "INT", "exit"]
