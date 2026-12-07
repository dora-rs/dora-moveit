"""Contract 1.2 source stamps: ``SourceStamper`` (adapter side) and ``SourceTracker`` (consumer side)."""

import dataclasses
import subprocess
import sys
import time
import uuid
from typing import Callable, Dict, Optional

from dora_moveit.controller.messages import ArmStatus, ContractError, JointState, SourceStamp, _ident

BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
MACOS_BOOT_ID_COMMAND = ("sysctl", "-n", "kern.bootsessionuuid")  # macOS has no BOOT_ID_PATH
_WHERE = f"Linux {BOOT_ID_PATH} or macOS `{' '.join(MACOS_BOOT_ID_COMMAND)}`"


def host_boot_id(path: str = BOOT_ID_PATH) -> str:
    """The stamping host's boot id, stripped: the file ``path`` (Linux ``/proc/sys/kernel/random/boot_id``); on macOS,
    where it does not exist, ``sysctl -n kern.bootsessionuuid``. Either value must be an identifier
    (``[A-Za-z0-9_.:-]``, 1 to 128 characters). Read once per call; callers cache it. ``RuntimeError`` when there is no
    such value: stamping needs a host boot id."""
    try:
        with open(path, "r", encoding="ascii") as f:
            value, source = f.read().strip(), path
    except FileNotFoundError as exc:
        if sys.platform != "darwin":
            raise RuntimeError(f"source stamping needs a host boot id ({_WHERE}); {path} does not exist on this "
                               f"{sys.platform} host") from exc
        value, source = _macos_boot_id(), " ".join(MACOS_BOOT_ID_COMMAND)
    except (OSError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"cannot read boot id from {path}: {exc}") from exc
    try:
        return _ident(value, "boot_id")
    except ContractError as exc:
        raise RuntimeError(f"boot id read from {source} is not an identifier: {exc}") from exc


def _macos_boot_id() -> str:
    cmd = " ".join(MACOS_BOOT_ID_COMMAND)
    try:
        out = subprocess.run(list(MACOS_BOOT_ID_COMMAND), capture_output=True, text=True, check=True, timeout=5)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"cannot read boot id with `{cmd}`: {exc}") from exc
    return out.stdout.strip()


class SourceStamper:
    """Stamps the messages one adapter process sends. One ``instance`` per process start; one seq counter per port.

    Call ``stamp_state`` / ``stamp_status`` only for a message that is sent: each call takes the port's next seq
    (from 1). A call that raises ``ValueError`` (read time lower than the port's previous one, or a negative value;
    an adapter bug, not a message to send) takes no seq. ``stamp_status`` also stamps ``stop`` with ``mono_ns()`` at
    the first call that shows a new ``(stop.id, stop.state)`` pair and keeps it while the pair is unchanged.
    """

    def __init__(self, boot_id: Optional[str] = None, instance: Optional[str] = None,
                 mono_ns: Callable[[], int] = time.monotonic_ns):
        self.boot_id = _ident(boot_id if boot_id is not None else host_boot_id(), "boot_id")
        self.instance = _ident(instance if instance is not None else str(uuid.uuid4()), "source_instance")
        self._mono_ns = mono_ns
        self._seq: Dict[str, int] = {"state": 0, "status": 0}
        self._read: Dict[str, int] = {"state": 0, "status": 0}
        self._stop_key = None
        self._stop_stamp = 0

    def _next(self, port: str, read_ns: int, uncertainty_ns: int) -> SourceStamp:
        if read_ns < 0 or uncertainty_ns < 0:
            raise ValueError("read_ns and uncertainty_ns must be >= 0")
        if read_ns < self._read[port]:
            raise ValueError(f"read_ns {read_ns} is lower than the previous {self._read[port]} on this port")
        self._seq[port] += 1
        self._read[port] = read_ns
        return SourceStamp(self._seq[port], read_ns, self.instance, self.boot_id, uncertainty_ns)

    def stamp_state(self, state: JointState, read_ns: int, uncertainty_ns: int = 0) -> JointState:
        return dataclasses.replace(state, source=self._next("state", read_ns, uncertainty_ns))

    def stamp_status(self, status: ArmStatus, read_ns: int, uncertainty_ns: int = 0) -> ArmStatus:
        source = self._next("status", read_ns, uncertainty_ns)
        stop = status.stop
        if stop is None:
            self._stop_key = None
        else:
            key = (stop.id, stop.state)
            if key != self._stop_key:
                self._stop_key = key
                self._stop_stamp = self._mono_ns()
            stop = dataclasses.replace(stop, stamp_mono_ns=self._stop_stamp)
        return dataclasses.replace(status, source=source, stop=stop)


class SourceTracker:
    """Checks the stamps of one message stream (one port). ``feed`` returns ``None`` when the message continues
    the stream, else a verdict. Checks in this order:

    1. ``None`` source: "unstamped" (state unchanged).
    2. ``boot_id`` differs from the tracker's: "boot_mismatch" (state unchanged).
    3. ``source_instance`` differs from the current one (when one is set): "new_instance"; the tracker adopts the
       new instance with this message as its last.
    4. First message ever: ``None`` (adopted).
    5. Same instance: seq == last + 1 and stamp >= last stamp: ``None``; seq <= last seq: "seq_repeat";
       seq > last + 1: "seq_gap"; otherwise (stamp < last stamp): "stamp_backwards".

    After a gap or backwards verdict ``last`` advances to this message, so one lost message is reported once.
    A repeat leaves ``last`` unchanged.
    """

    def __init__(self, boot_id: str):
        self.boot_id = boot_id
        self.instance: Optional[str] = None
        self.last: Optional[SourceStamp] = None

    def feed(self, source: Optional[SourceStamp]) -> Optional[str]:
        if source is None:
            return "unstamped"
        if source.boot_id != self.boot_id:
            return "boot_mismatch"
        last = self.last
        if self.instance is not None and source.source_instance != self.instance:
            self.instance, self.last = source.source_instance, source
            return "new_instance"
        if last is None:
            self.instance, self.last = source.source_instance, source
            return None
        if source.seq <= last.seq:
            return "seq_repeat"
        verdict = None
        if source.seq > last.seq + 1:
            verdict = "seq_gap"
        elif source.stamp_mono_ns < last.stamp_mono_ns:
            verdict = "stamp_backwards"
        self.last = source
        return verdict
