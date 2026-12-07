"""arm-exec/2 sample store: stamped joint-state and status messages (contract 1.2) and what they prove.

A pure layer: it never reads a clock; every time is a parameter or a source stamp. It answers three questions: has a
motion arrived (``arrival``, ``gripper_sample``), what does the stop evidence say (``system_role``, ``joint_role``,
``gripper_role``), and is the stream usable (``stream_state``, ``restart_required``). Thresholds (stillness, window
length policy, maximum gap) are the SDK's to judge: the store reports ``max_gap_ns`` and the range and never refuses
on them; the only length rule is the Design's (span >= ``window_ns``, at least 2 samples).
"""

from collections import deque
from typing import Deque, Dict, List, NamedTuple, Optional, Tuple

from dora_moveit.arm_exec.codec import u64_str
from dora_moveit.controller.messages import ArmStatus, JointState, SourceStamp
from dora_moveit.controller.source_stamps import SourceTracker

JOINT_SOURCE_ID = "arm_joint_state"
STATUS_SOURCE_ID = "arm_status"

# B3: tracker verdict -> BACKEND_UNCONFIRMED detail (a repeat is a seq discontinuity).
_DETAIL = {
    "unstamped": "UNSTAMPED",
    "boot_mismatch": "BOOT_MISMATCH",
    "new_instance": "NEW_INSTANCE",
    "seq_gap": "SEQ_GAP",
    "seq_repeat": "SEQ_GAP",
    "stamp_backwards": "STAMP_BACKWARDS",
}
_GRIPPER_POSITIVE = ("idle", "reached", "blocked")
_GRIPPER_STOP_FAULTS = ("stopped", "estop")


class Verdict(NamedTuple):
    kind: str  # "ok" | "pending" | "unconfirmed"
    detail: Optional[str]
    value: Optional[dict]


def _ok(value: dict) -> Verdict:
    return Verdict("ok", None, value)


def _pending() -> Verdict:
    return Verdict("pending", "STOP_PENDING", None)


def _unconfirmed(detail: str) -> Verdict:
    return Verdict("unconfirmed", detail, None)


class _Entry:
    __slots__ = ("msg", "source", "detail", "t", "positions")

    def __init__(self, msg, source: Optional[SourceStamp], detail: Optional[str], t: int, positions=None):
        self.msg = msg
        self.source = source
        self.detail = detail  # B3 detail of the tracker verdict for this message; None when it continues the stream
        self.t = t  # eviction clock: the stamp, or the port's last stamp for an unstamped message
        self.positions = positions


class _StopReport(NamedTuple):
    state: str
    changed_ns: Optional[int]
    status: ArmStatus


class SampleStore:
    def __init__(self, boot_id: str, joint_names: Tuple[str, ...], history_ns: int):
        self.boot_id = boot_id
        self.joint_names = tuple(joint_names)
        self.history_ns = history_ns
        self.restart_required = False
        self._trackers = {"joint": SourceTracker(boot_id), "status": SourceTracker(boot_id)}
        self._joints: Deque[_Entry] = deque()
        self._statuses: Deque[_Entry] = deque()
        self._stops: Dict[str, _StopReport] = {}
        self._pinned: Optional[str] = None  # the latest revoke's stop id: its report is never evicted (B22)
        self._last_t = {"joint": 0, "status": 0}

    # ------------------------------------------------------------ recording

    def pin_stop(self, stop_id: Optional[str]) -> None:
        """Keep the report of ``stop_id`` (the latest revoke's stop) past the history until a newer pin (Ruling B22):
        a confirmed stop is reported once with its ``stamp_mono_ns`` and re-sent unchanged, so without the pin its
        proof would expire with the history. While latched, every event that could void that proof already sets
        ``needs_revoke`` or ``restart_required``; the joint window still needs samples inside the history."""
        self._pinned = stop_id

    def _record(self, port: str, queue: Deque[_Entry], msg, positions=None) -> Optional[str]:
        """Keep the message; return the tracker's verdict (None: the message continues the stream)."""
        source = msg.source
        verdict = self._trackers[port].feed(source)
        if verdict in ("new_instance", "boot_mismatch"):
            self.restart_required = True
        if source is not None and source.boot_id == self.boot_id:
            self._last_t[port] = max(self._last_t[port], source.stamp_mono_ns)
        t = source.stamp_mono_ns if source is not None and source.boot_id == self.boot_id else self._last_t[port]
        queue.append(_Entry(msg, source, _DETAIL.get(verdict) if verdict else None, t, positions))
        self._check_instances()
        while queue and queue[0].t < self._last_t[port] - self.history_ns:
            queue.popleft()
        return verdict

    def _check_instances(self) -> None:
        joint, status = self._trackers["joint"].instance, self._trackers["status"].instance
        if joint is not None and status is not None and joint != status:
            self.restart_required = True

    def on_joint_state(self, js: JointState) -> None:
        positions: Dict[str, float] = {}
        for chain in js.chains.values():
            for name, pos in zip(chain.names, chain.position):
                positions[name] = pos
        self._record("joint", self._joints, js, positions)

    def on_status(self, st: ArmStatus) -> None:
        """Keep the status; its stop report replaces the last one of that stop id only when the status continues the
        stream (a repeat, a backwards stamp, a gap or another instance never overwrites it)."""
        verdict = self._record("status", self._statuses, st)
        if verdict is None and st.stop is not None:  # None: stamped, this boot, the current instance, next seq
            self._stops[st.stop.id] = _StopReport(st.stop.state, st.stop.stamp_mono_ns, st)
        horizon = self._last_t["status"] - self.history_ns
        for key in [k for k, r in self._stops.items()
                    if r.changed_ns is not None and r.changed_ns < horizon and k != self._pinned]:
            del self._stops[key]

    # ------------------------------------------------------------ stream

    def stream_state(self) -> Optional[str]:
        """``None`` when the stream is usable, else ``UNSTAMPED``, ``BOOT_MISMATCH`` or ``NEW_INSTANCE``.

        Ready needs a stamped message of this boot on both ports (else ``UNSTAMPED``); freshness is the caller's job.

        The latest message of each port decides (a later clean message clears an unstamped or foreign-boot one); the
        joint and status ports must also come from the same ``source_instance``.
        """
        for queue in (self._joints, self._statuses):
            if queue and queue[-1].detail in ("UNSTAMPED", "BOOT_MISMATCH", "NEW_INSTANCE"):
                return queue[-1].detail
        joint, status = self._trackers["joint"].instance, self._trackers["status"].instance
        if joint is None or status is None:
            return "UNSTAMPED"  # a port with no stamped message of this boot yet is not ready
        if joint != status:
            return "NEW_INSTANCE"
        return None

    # ------------------------------------------------------------ time

    def _time(self, source: SourceStamp) -> dict:
        return {"value_ns": u64_str(source.stamp_mono_ns), "uncertainty_ns": u64_str(source.uncertainty_ns),
                "clock_domain": self.boot_id}

    def _current(self, port: str, queue: Deque[_Entry], since_ns: int) -> List[_Entry]:
        """Stamped entries of the port's current instance, stamped at or after ``since_ns``, oldest first."""
        instance = self._trackers[port].instance
        return [e for e in queue if e.source is not None and e.source.boot_id == self.boot_id
                and e.source.source_instance == instance and e.source.stamp_mono_ns >= since_ns]

    # ------------------------------------------------------------ arrival

    def arrival(self, final_joints: Dict[str, float], tol: float, since_ns: int) -> Optional[dict]:
        """A ``Measured`` value from the newest joint sample (current instance, stamped at or after ``since_ns``)
        within ``tol`` of ``final_joints`` on every joint; ``None`` when there is none."""
        for e in reversed(self._current("joint", self._joints, since_ns)):
            pos = e.positions
            if all(name in pos and abs(pos[name] - target) <= tol for name, target in final_joints.items()):
                return {"source_id": JOINT_SOURCE_ID, "seq": u64_str(e.source.seq),
                        "sampled_at": self._time(e.source),
                        "positions": {name: pos[name] for name in final_joints}, "tolerance_rad": tol}
        return None

    def gripper_sample(self, command_id: str, state: str, since_ns: int) -> Optional[dict]:
        """A ``GripperMeasured`` value from the first stamped status (current instance, at or after ``since_ns``)
        whose ``end_effector`` has this id and state; ``None`` when there is none."""
        for e in self._current("status", self._statuses, since_ns):
            ee = e.msg.end_effector
            if ee is not None and ee.id == command_id and ee.state == state:
                return {"outcome": state, "position": ee.position, "source_id": STATUS_SOURCE_ID,
                        "seq": u64_str(e.source.seq), "sampled_at": self._time(e.source)}
        return None

    # ------------------------------------------------------------ evidence

    def system_role(self, stop_id: Optional[str], ack_ns: int, active: bool) -> Verdict:
        if stop_id is None:
            return _unconfirmed("NO_FENCE_STOP")
        report = self._stops.get(stop_id)
        if report is None or report.state == "issued":
            return _pending()
        if report.state != "confirmed":  # "failed" (any other state is no confirmation either)
            return _unconfirmed("STOP_FAILED")
        if report.changed_ns is None:
            return _unconfirmed("UNSTAMPED")
        if report.changed_ns < ack_ns:
            return _unconfirmed("STOP_BEFORE_FENCE")
        if active:
            return _unconfirmed("MOTION_ACTIVE")
        source = report.status.source
        return _ok({"source_id": STATUS_SOURCE_ID, "source_instance": source.source_instance,
                    "seq": u64_str(source.seq), "sampled_at": self._time(source), "stop_id": stop_id,
                    "stop_state": "confirmed",
                    "stop_changed_at": {"value_ns": u64_str(report.changed_ns),
                                        "uncertainty_ns": u64_str(source.uncertainty_ns),
                                        "clock_domain": self.boot_id}})

    def joint_role(self, after_ns: int, source_instance: str, window_ns: int) -> Verdict:
        """The joint window: samples of ``source_instance`` stamped at or after ``after_ns`` (the caller passes the
        later of the stop confirmation and the ack), ending at the newest sample. A break inside it (any
        non-continuing message, a foreign instance or boot, an unstamped message) is unconfirmed, never a short
        positive; a clean window shorter than ``window_ns`` or with fewer than 2 samples is pending."""
        entries = list(self._joints)

        def good(e: _Entry) -> bool:
            return (e.source is not None and e.source.boot_id == self.boot_id
                    and e.source.source_instance == source_instance)

        start = 0
        for i, e in enumerate(entries):  # anchor: the last good sample before the confirmation, ahead of the window
            if good(e):
                if e.source.stamp_mono_ns >= after_ns:
                    break  # the window began; a later lower stamp is a backwards break, not an anchor
                start = i + 1
        region = entries[start:]
        first = next((i for i, e in enumerate(region) if good(e) and e.source.stamp_mono_ns >= after_ns), None)
        if first is None:
            for e in region:
                if e.detail is not None and e.detail != "NEW_INSTANCE":
                    return _unconfirmed(e.detail)
                if e.source is not None and e.source.boot_id == self.boot_id:
                    return _unconfirmed("NEW_INSTANCE")  # a stamped sample of another instance only
            return _pending()
        for e in region[:first]:  # leading messages: only foreign stamps before the confirmation are skippable
            if e.detail is not None and e.detail != "NEW_INSTANCE":
                return _unconfirmed(e.detail)
            if (e.source is not None and e.source.boot_id == self.boot_id
                    and e.source.source_instance != source_instance and e.source.stamp_mono_ns >= after_ns):
                return _unconfirmed("NEW_INSTANCE")
        window = region[first:]
        for n, e in enumerate(window):
            if e.source is not None and e.source.boot_id == self.boot_id \
                    and e.source.source_instance != source_instance:
                return _unconfirmed("NEW_INSTANCE")
            if n > 0 and e.detail is not None:
                return _unconfirmed(e.detail)
        if any(name not in e.positions for e in window for name in self.joint_names):
            return _unconfirmed("JOINTS_MISSING")  # a sample that lacks a joint proves nothing about it
        if len(window) < 2:
            return _pending()
        start_src, end_src = window[0].source, window[-1].source
        if end_src.stamp_mono_ns - start_src.stamp_mono_ns < window_ns:
            return _pending()
        stamps = [e.source.stamp_mono_ns for e in window]
        ranges = {}
        for name in self.joint_names:
            values = [e.positions[name] for e in window]
            ranges[name] = max(values) - min(values)
        return _ok({"source_id": JOINT_SOURCE_ID, "source_instance": source_instance,
                    "first_seq": u64_str(start_src.seq), "last_seq": u64_str(end_src.seq),
                    "samples": u64_str(len(window)),
                    "window_start": self._time(start_src), "window_end": self._time(end_src),
                    "max_gap_ns": u64_str(max(b - a for a, b in zip(stamps, stamps[1:]))),
                    "joint_position_range_rad": ranges})

    def gripper_role(self, after_ns: int) -> Verdict:
        """The newest stamped status at or after ``after_ns`` decides: settled is ok, ``moving`` pending."""
        newest = None
        for e in self._statuses:
            if e.source is not None and e.source.boot_id == self.boot_id and e.source.stamp_mono_ns >= after_ns:
                if newest is None or e.source.stamp_mono_ns >= newest.source.stamp_mono_ns:
                    newest = e
        if newest is None:
            return _pending()
        ee = newest.msg.end_effector
        if ee is None:
            return _unconfirmed("NO_GRIPPER_STATE")
        if ee.state == "moving":
            return _pending()
        if ee.state in _GRIPPER_POSITIVE or (ee.state == "failed" and ee.fault in _GRIPPER_STOP_FAULTS):
            source = newest.source
            return _ok({"source_id": STATUS_SOURCE_ID, "source_instance": source.source_instance,
                        "seq": u64_str(source.seq), "sampled_at": self._time(source), "state": ee.state,
                        "fault": ee.fault})
        return _unconfirmed("GRIPPER_FAULT")
