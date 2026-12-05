"""A child process that records the signals it gets, shared by the signal-handling tests."""
import sys

STUB_CHILD = r'''
import signal, sys, time
from pathlib import Path
log = Path(sys.argv[1])
mode = sys.argv[2]          # "graceful": exit 0.3 s after SIGINT; "stubborn": ignore SIGINT and SIGTERM
def note(what):
    with log.open("a") as f:
        f.write(what + "\n")
def on_int(signum, frame):
    note("INT")
    if mode == "graceful":
        time.sleep(0.3)
        note("exit")
        sys.exit(0)
signal.signal(signal.SIGINT, on_int)
signal.signal(signal.SIGTERM, lambda s, f: note("TERM"))
note("ready")
while True:
    time.sleep(0.05)
'''


def stub_cmd(tmp_path, mode):
    script = tmp_path / "child.py"
    script.write_text(STUB_CHILD)
    return [sys.executable, str(script), str(tmp_path / "signals.txt"), mode]


def signals(tmp_path):
    p = tmp_path / "signals.txt"
    return p.read_text().split() if p.exists() else []
