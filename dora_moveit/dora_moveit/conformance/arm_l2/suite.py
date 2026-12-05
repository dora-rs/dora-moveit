"""L2: render the arm's sim adapter with the core backbone and the core's L2 app, run it in dora, judge the record.

``run_l2(packages, arm, workspace, work, overrides)`` returns ``{..., "checks": [...]}`` with one check per id in
``checks.L2_IDS``. All six are SKIP when the arm has no ``kind: sim`` adapter or its mode is ``trajectory``.

The flow is written to ``<workspace>/flows/l2_<arm>/``; the record, ``dora.log`` and nothing else go to
``<work>/L2/``. The dataflow does not end by itself (the backbone nodes run on timers), so once the app has
recorded its end the suite gives it ``APP_EXIT_GRACE_S`` and then sends ``dora run`` one SIGINT, as Ctrl-C would;
how and when it ended is appended to the record (``dataflow_exit``), which ``L2.shutdown`` judges.

Tolerances: the executor runs with the sim adapter's ``tolerances`` and the ``--set`` overrides the executor reads
(the renderer writes them into its env); the judge, and the app's own waits (``L2_STOP_CONFIRM_TIMEOUT_S``), use
the contract defaults with only the ``--set`` overrides applied, so a package cannot loosen its own L2 bar.

``sim_override`` (selftest only, not a command line option): a node file that replaces the sim adapter's
``path``/``module`` (its env, inputs and outputs stay), e.g. ``dora_moveit/tests/conformance/fixtures/stand_ins/sim_frozen.py``; the
result and the rendered ``render.json`` name it.
"""

from __future__ import annotations

import dataclasses
import json
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from dora_moveit.conformance.arm_check.report import Check
from dora_moveit.conformance._dora_guard import guarded, pdeathsig_preexec
from dora_moveit.conformance.arm_l1.run import UsageError, _signal_group, _wait, dora_env, find_dora
from dora_moveit.conformance.arm_l2.checks import L2_IDS, judge_l2, load_record, skip_all
from dora_moveit.controller.messages import DEFAULTS, ContractDefaults
from dora_moveit.description.arm import DescriptionError
from dora_moveit.description.package import Adapter, App, Package, PackageError, load_package
from dora_moveit.render.render import TOLERANCE_ENV, FlowRequest, Rendered, RenderError, render_flow, write_rendered

APP_MODULE = "dora_moveit.conformance.arm_l2.app"
APP_NAME = "conformance_l2"
APP_EXIT_GRACE_S = 2.0    # after the app's end: time for the dataflow to end by itself before the SIGINT
STOP_WAIT_S = 20.0        # after the SIGINT: then SIGTERM, and SIGKILL 5 s later
BUDGET_S = 300.0          # the whole run; past it the dataflow is stopped (the app never ended)
POLL_S = 0.2
TRACEBACK = "Traceback (most recent call last)"


def _load(packages: Sequence[Union[Path, Package]]) -> List[Package]:
    return [p if isinstance(p, Package) else load_package(Path(p)) for p in packages]


def find_sim(packages: Sequence[Package], arm: str) -> Tuple[Optional[Tuple[Package, Adapter]], str]:
    """The arm's first ``kind: sim`` adapter (package order, then manifest order), or ``None`` and why L2 skips."""
    sims = [(p, a) for p in packages for a in p.adapters.values() if a.arm == arm and a.kind == "sim"]
    if not sims:
        return None, f"arm {arm!r} declares no sim adapter (kind: sim); L2 needs one"
    pkg, adapter = sims[0]
    if adapter.mode == "trajectory":
        return None, (f"sim adapter {adapter.name} is in trajectory mode; L2 runs setpoint-mode sims only "
                      f"(dora-mujoco is a setpoint adapter)")
    note = "" if len(sims) == 1 else f" (first of {[a.name for _, a in sims]})"
    return (pkg, adapter), f"sim adapter {adapter.name}{note}"


def judge_defaults(overrides: Mapping[str, float] = None) -> ContractDefaults:
    """The contract defaults with the ``--set`` overrides: the bar L2 is judged by (not the adapter's tolerances)."""
    return dataclasses.replace(DEFAULTS, **dict(overrides or {}))


def render_l2(packages: Sequence[Union[Path, Package]], arm: str, workspace: Path, work: Path,
              overrides: Mapping[str, float] = None, sim_override: Optional[Path] = None,
              python: str = sys.executable) -> Rendered:
    """The L2 flow in memory (``RenderError`` when it cannot be rendered, ``ValueError`` without a sim adapter)."""
    packages = _load(packages)
    found, why = find_sim(packages, arm)
    if found is None:
        raise ValueError(why)
    pkg, adapter = found
    if sim_override is not None:
        stand_in = dataclasses.replace(adapter, path=Path(sim_override).resolve(), module=None, args="")
        packages = [dataclasses.replace(p, adapters={**p.adapters, adapter.name: stand_in}) if p is pkg else p
                    for p in packages]
    record = (Path(work) / "L2" / "record.jsonl").resolve()
    d = judge_defaults(overrides)
    app = App(name=APP_NAME, path=None, module=APP_MODULE, uses=("move_group",),
              env={"L2_RECORD": str(record),
                   "L2_STOP_CONFIRM_TIMEOUT_S": repr(float(d.stop_confirm_timeout_s))})
    req = FlowRequest(adapter=adapter.name, app=APP_NAME, name=f"l2_{arm}")
    extra = {k: float(v) for k, v in (overrides or {}).items() if k in TOLERANCE_ENV}
    return render_flow(packages, req, Path(workspace), python, extra, app_override=app)


def _new_lines(path: Path, offset: int) -> Tuple[str, int]:
    try:
        with path.open("rb") as fh:
            fh.seek(offset)
            data = fh.read()
    except OSError:
        return "", offset
    cut = data.rfind(b"\n") + 1  # only whole lines
    return data[:cut].decode("utf-8", "replace"), offset + cut


def run_dataflow(dora: str, yml: Path, record: Path, log_path: Path, denv: Dict[str, str],
                 say: Callable[[str], None] = lambda s: None) -> dict:
    """Run ``dora run yml`` until the app has ended (plus the grace), then SIGINT; returns how it ended."""
    t_start = time.time()
    offset, app_done_t, stopped, sigint_t = 0, None, "self", None
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(guarded([dora, "run", str(yml)]), cwd=yml.parent, env=denv, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                preexec_fn=pdeathsig_preexec())
        try:
            while proc.poll() is None:
                time.sleep(POLL_S)
                if app_done_t is None:
                    text, offset = _new_lines(record, offset)
                    if '"event": "end"' in text or '"event": "error"' in text:
                        app_done_t = time.time()
                        say("the L2 app ended")
                now = time.time()
                late = app_done_t is not None and now - app_done_t >= APP_EXIT_GRACE_S
                if sigint_t is None and (late or now - t_start > BUDGET_S):
                    if app_done_t is None:
                        say(f"the L2 app did not end within {BUDGET_S:.0f} s: stopping the dataflow")
                    proc.send_signal(signal.SIGINT)
                    sigint_t, stopped = now, "interrupt"
                if sigint_t is not None and proc.poll() is None and now - sigint_t > STOP_WAIT_S:
                    stopped = "kill"
                    _signal_group(proc, signal.SIGTERM)
                    if not _wait(proc, 5.0):
                        _signal_group(proc, signal.SIGKILL)
                        proc.wait()
        except KeyboardInterrupt:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                if not _wait(proc, STOP_WAIT_S):
                    _signal_group(proc, signal.SIGKILL)
                    proc.wait()
            raise
    t_exit = time.time()
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return {"t": t_exit, "exit_code": proc.returncode, "stopped": stopped, "tracebacks": text.count(TRACEBACK),
            "wall_s": round(t_exit - t_start, 1)}


def run_l2(packages: Sequence[Union[Path, Package]], arm: str, workspace: Path, work: Path,
           overrides: Mapping[str, float] = None, sim_override: Optional[Path] = None,
           log: Callable[[str], None] = print) -> dict:
    """Render, run and judge L2; returns ``{adapter, flow, render_id, ..., checks: [{id, status, detail}]}``."""
    overrides = dict(overrides or {})
    try:
        loaded = _load(packages)
    except (PackageError, DescriptionError, OSError) as exc:
        reason = f"the packages did not load: {str(exc).splitlines()[0]}"
        return {"skipped": reason, "checks": [c.as_dict() for c in skip_all(reason)]}
    found, why = find_sim(loaded, arm)
    if found is None:
        return {"skipped": why, "checks": [c.as_dict() for c in skip_all(why)]}
    pkg, adapter = found
    d = judge_defaults(overrides)
    out = {"adapter": adapter.name, "package": pkg.name, "sim_override": str(sim_override) if sim_override else None,
           "defaults_overridden": {f.name: getattr(d, f.name) for f in dataclasses.fields(d)
                                   if getattr(d, f.name) != getattr(DEFAULTS, f.name)}}
    try:
        rendered = render_l2(loaded, arm, workspace, work, overrides, sim_override)
    except (RenderError, PackageError, DescriptionError, OSError) as exc:
        reason = f"the L2 flow did not render: {str(exc)}".replace("\n", " ")
        return {**out, "checks": [Check(i, "FAIL", reason).as_dict() for i in L2_IDS]}
    denv = dora_env()
    dora = find_dora(denv)
    if dora is None:
        raise UsageError("dora not found (put the dora CLI on PATH or in this interpreter's environment)")
    yml = write_rendered(rendered, Path(workspace))
    l2_dir = Path(work).resolve() / "L2"
    l2_dir.mkdir(parents=True, exist_ok=True)
    record, log_path = l2_dir / "record.jsonl", l2_dir / "dora.log"
    for f in (record, log_path):
        f.unlink(missing_ok=True)  # an app that never starts must not be judged on an earlier record
    log(f"  L2: running {yml} ({adapter.name}{', stand-in ' + str(sim_override) if sim_override else ''})")
    ended = run_dataflow(dora, yml, record, log_path, denv, say=lambda s: log(f"  L2: {s}"))
    with record.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "dataflow_exit", **{k: ended[k] for k in
                                                          ("t", "exit_code", "stopped", "tracebacks")}}) + "\n")
    log(f"  L2: dora run ended ({ended['stopped']}, exit {ended['exit_code']}, {ended['wall_s']:.0f} s)")
    checks = judge_l2(load_record(record), pkg.arm(arm), d)
    return {**out, "flow": str(yml), "render_id": rendered.render_id, "record": str(record), "dora_log": str(log_path),
            "wall_s": ended["wall_s"], "exit_code": ended["exit_code"], "stopped": ended["stopped"],
            "checks": [c.as_dict() for c in checks]}
