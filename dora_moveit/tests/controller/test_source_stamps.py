"""SourceStamper and SourceTracker (contract 1.2)."""

import itertools

import pytest

from dora_moveit.controller.messages import Ack, ArmStatus, ChainState, JointState, SourceStamp
from dora_moveit.controller.source_stamps import SourceStamper, SourceTracker, host_boot_id


def _js():
    return JointState(1.0, {"arm": ChainState(("j1",), (0.0,), None)})


def _st(stop=None):
    return ArmStatus(1.0, "1.2", "setpoint", None, True, None, stop, None, None, None)


def _stamper(**kw):
    return SourceStamper(boot_id="boot-1", instance="inst-1", **kw)


def _counter(start=1000, step=1000):
    it = itertools.count(start, step)
    return lambda: next(it)


def test_seq_per_port_from_one():
    s = _stamper()
    assert [s.stamp_state(_js(), 10 * k).source.seq for k in (1, 2)] == [1, 2]
    assert s.stamp_status(_st(), 5).source.seq == 1
    assert s.stamp_state(_js(), 30).source.seq == 3
    assert s.stamp_status(_st(), 6).source.seq == 2


def test_read_stamp_kept():
    out = _stamper().stamp_state(_js(), 500, uncertainty_ns=7)
    assert out.source == SourceStamp(1, 500, "inst-1", "boot-1", 7)
    assert out.chains == _js().chains


def test_defaults():
    s = SourceStamper()
    assert s.instance and s.boot_id == host_boot_id()


def test_stamps_never_decrease():
    s = _stamper()
    s.stamp_state(_js(), 500)
    with pytest.raises(ValueError):
        s.stamp_state(_js(), 400)
    s.stamp_state(_js(), 500)
    s.stamp_status(_st(), 900)
    with pytest.raises(ValueError):
        s.stamp_status(_st(), 899)


def test_rejected_call_takes_no_seq():
    s = _stamper()
    s.stamp_state(_js(), 500)
    with pytest.raises(ValueError):
        s.stamp_state(_js(), 400)
    with pytest.raises(ValueError):
        s.stamp_state(_js(), 600, uncertainty_ns=-1)
    with pytest.raises(ValueError):
        s.stamp_state(_js(), -1)
    assert s.stamp_state(_js(), 600).source.seq == 2
    with pytest.raises(ValueError):
        s.stamp_status(_st(), -5)
    assert s.stamp_status(_st(), 0).source.seq == 1


def test_stop_stamp_on_change():
    s = _stamper(mono_ns=_counter())
    assert s.stamp_status(_st(Ack("a", "issued")), 1).stop.stamp_mono_ns == 1000
    assert s.stamp_status(_st(Ack("a", "issued")), 2).stop.stamp_mono_ns == 1000
    assert s.stamp_status(_st(Ack("a", "confirmed")), 3).stop.stamp_mono_ns == 2000
    assert s.stamp_status(_st(Ack("a", "confirmed")), 4).stop.stamp_mono_ns == 2000
    assert s.stamp_status(_st(Ack("a", "issued")), 5).stop.stamp_mono_ns == 3000
    assert s.stamp_status(_st(None), 6).stop is None
    assert s.stamp_status(_st(Ack("b", "issued")), 7).stop.stamp_mono_ns == 4000


def test_host_boot_id_reads_file(tmp_path):
    p = tmp_path / "boot_id"
    p.write_text("abc-123\n")
    assert host_boot_id(str(p)) == "abc-123"
    missing = str(tmp_path / "nope")
    with pytest.raises(RuntimeError, match="nope"):
        host_boot_id(missing)
    p.write_text("bad value!\n")
    with pytest.raises(RuntimeError, match="boot_id"):
        host_boot_id(str(p))


def _ss(seq, stamp=100, inst="i", boot="b"):
    return SourceStamp(seq, stamp, inst, boot)


def test_tracker_verdicts():
    t = SourceTracker("b")
    assert t.feed(_ss(1)) is None
    assert t.feed(_ss(2)) is None
    assert t.feed(_ss(4)) == "seq_gap"
    assert t.feed(_ss(4)) == "seq_repeat"
    assert t.feed(_ss(5, stamp=50)) == "stamp_backwards"
    assert t.last.seq == 5
    assert t.feed(_ss(6, stamp=60, boot="other")) == "boot_mismatch"
    assert t.last.seq == 5
    assert t.feed(_ss(1, inst="j")) == "new_instance"
    assert t.instance == "j"
    assert t.feed(_ss(2, inst="j")) is None
    assert t.feed(None) == "unstamped"
    assert t.last.seq == 2


def test_tracker_gap_reported_once():
    t = SourceTracker("b")
    t.feed(_ss(1))
    assert t.feed(_ss(3)) == "seq_gap"
    assert t.feed(_ss(4)) is None
