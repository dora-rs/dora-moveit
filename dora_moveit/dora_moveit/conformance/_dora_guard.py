"""A guard process that makes ``dora run`` receive exactly one SIGINT.

The conformance runners start ``dora run`` with ``PR_SET_PDEATHSIG = SIGINT`` so a killed runner still stops the
dataflow. The kernel sends that signal on every reparenting of the child's parent, and the runner is multi-threaded
(numeric libraries start threads at import), so a SIGKILLed runner can deliver the signal twice. dora-rs exits
immediately on its second SIGINT, which can leave an arm adapter without its graceful stop.

The guard sits between the runner and ``dora run``. It is single-threaded, so its own pdeath signal arrives once, and
it forwards at most one SIGINT to the child however many SIGINT/SIGTERM/SIGHUP it receives. Run it as a script with
``-I`` (see ``guarded``): it only uses the standard library and must not import ``dora_moveit``.
"""
import ctypes
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence

GUARD_PATH = Path(__file__).resolve()

_PR_SET_PDEATHSIG = 1
_SIGNALS = tuple(getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n))


def guarded(cmd: Sequence[str]) -> List[str]:
    """``cmd`` run under the guard (unchanged where signal.pthread_sigmask is missing: the guard cannot work there)."""
    if not hasattr(signal, "pthread_sigmask"):
        return list(cmd)
    return [sys.executable, "-I", str(GUARD_PATH), "--", *cmd]


def pdeathsig_preexec(sig: int = signal.SIGINT) -> Optional[Callable[[], None]]:
    """Linux: the child gets ``sig`` when this process dies, even by SIGKILL (prctl PR_SET_PDEATHSIG)."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        prctl = ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError):
        return None
    parent = os.getpid()

    def preexec() -> None:
        prctl(_PR_SET_PDEATHSIG, int(sig), 0, 0, 0)
        if os.getppid() != parent:  # the parent died before prctl took effect: do not start the child at all
            os._exit(1)
    return preexec


def main(argv: Sequence[str]) -> int:
    args = list(argv)
    if args[:1] == ["--"]:
        args = args[1:]
    if not args:
        return 2
    state = {"first": None, "child": None, "forwarded": False}

    def forward() -> None:
        if state["first"] is not None and state["child"] is not None and not state["forwarded"]:
            state["forwarded"] = True
            state["child"].send_signal(signal.SIGINT)

    def on_signal(signum, frame) -> None:
        if state["first"] is None:
            state["first"] = signum
        forward()

    for s in _SIGNALS:
        signal.signal(s, on_signal)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, _SIGNALS)

    if state["first"] is not None:
        return 128 + state["first"]
    child = subprocess.Popen(args, preexec_fn=pdeathsig_preexec())
    signal.pthread_sigmask(signal.SIG_BLOCK, _SIGNALS)  # no handler between the checks and the send in forward()
    try:
        state["child"] = child
        forward()
    finally:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, _SIGNALS)

    code = child.wait()
    if code >= 0:
        return code
    died_of = -code
    try:
        signal.signal(died_of, signal.SIG_DFL)
    except (OSError, ValueError):  # SIGKILL/SIGSTOP: nothing to reset
        pass
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {died_of})
    os.kill(os.getpid(), died_of)
    return 128 + died_of


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
