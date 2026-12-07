"""SourceStamper and SourceTracker (contract 1.2)."""

import itertools
import subprocess
import types

import pytest

from dora_moveit.controller import source_stamps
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


def test_status_read_uncertainty_kept_and_validated():
    s = _stamper()
    assert s.stamp_status(_st(), 500, uncertainty_ns=7).source == SourceStamp(1, 500, "inst-1", "boot-1", 7)
    assert s.stamp_status(_st(), 600).source.uncertainty_ns == 0
    with pytest.raises(ValueError):
        s.stamp_status(_st(), 700, uncertainty_ns=-1)
    assert s.stamp_status(_st(), 700, uncertainty_ns=3).source.seq == 3  # the refused call took no seq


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


class _Sysctl:
    """Stands in for ``subprocess.run`` of ``sysctl``: returns ``out`` or raises ``exc``; records the command."""

    def __init__(self, out="", exc=None):
        self.out, self.exc, self.calls = out, exc, []

    def __call__(self, cmd, **kw):
        self.calls.append(list(cmd))
        if self.exc is not None:
            raise self.exc
        return types.SimpleNamespace(stdout=self.out, returncode=0)


def test_host_boot_id_on_macos_asks_sysctl(tmp_path, monkeypatch):
    run = _Sysctl("5A1B2C3D-0000-4E5F-8A9B-0123456789AB\n")
    monkeypatch.setattr(source_stamps.sys, "platform", "darwin")
    monkeypatch.setattr(source_stamps.subprocess, "run", run)
    assert host_boot_id(str(tmp_path / "no_proc")) == "5A1B2C3D-0000-4E5F-8A9B-0123456789AB"
    assert run.calls == [["sysctl", "-n", "kern.bootsessionuuid"]]
    run.out = "not an id!\n"  # the same identifier rule as the Linux value
    with pytest.raises(RuntimeError, match="kern.bootsessionuuid"):
        host_boot_id(str(tmp_path / "no_proc"))
    for exc in (FileNotFoundError("sysctl"), subprocess.CalledProcessError(1, "sysctl"),
                subprocess.TimeoutExpired("sysctl", 5)):
        monkeypatch.setattr(source_stamps.subprocess, "run", _Sysctl(exc=exc))
        with pytest.raises(RuntimeError, match="kern.bootsessionuuid"):
            host_boot_id(str(tmp_path / "no_proc"))


def test_host_boot_id_on_linux_prefers_proc(tmp_path, monkeypatch):
    p = tmp_path / "boot_id"
    p.write_text("abc-123\n")
    run = _Sysctl("never-asked")
    monkeypatch.setattr(source_stamps.subprocess, "run", run)
    for platform in ("linux", "darwin"):  # a file that exists is read on any host
        monkeypatch.setattr(source_stamps.sys, "platform", platform)
        assert host_boot_id(str(p)) == "abc-123"
    assert run.calls == []


@pytest.mark.parametrize("platform", ["linux", "win32", "freebsd14"])
def test_host_boot_id_elsewhere_is_a_clear_error(tmp_path, monkeypatch, platform):
    run = _Sysctl("never-asked")
    monkeypatch.setattr(source_stamps.sys, "platform", platform)
    monkeypatch.setattr(source_stamps.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="needs a host boot id") as e:
        host_boot_id(str(tmp_path / "no_proc"))
    assert "kern.bootsessionuuid" in str(e.value) and "/proc/sys/kernel/random/boot_id" in str(e.value)
    assert run.calls == []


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
