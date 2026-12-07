"""The published arm-exec/2 schema, test vectors and SHA-256 files (what the SDK copies byte for byte)."""

import hashlib
import json
import subprocess
import sys

import pytest

from dora_moveit.arm_exec import SCHEMA_PATH, VECTORS_PATH
from dora_moveit.arm_exec.codec import WireError, canonical, load_schema, parse_strict
from dora_moveit.description.versions import fingerprint, load_versions

REPO = SCHEMA_PATH.parents[3]
TOOL = REPO / "tools" / "arm_exec_vectors.py"

SCHEMA = load_schema(SCHEMA_PATH)
VECTORS = json.loads(VECTORS_PATH.read_text(encoding="utf-8")) if VECTORS_PATH.exists() else []

R54_NAMES = {
    "describe", "describe-no-fence-cap",
    "lookup-arm-executed-measured", "lookup-arm-plan-only", "lookup-arm-plan-only-with-measured",
    "lookup-gripper-reached", "lookup-gripper-blocked", "lookup-gripper-plan-only",
    "lookup-gripper-plan-only-with-measured", "lookup-gripper-executed-without-measured",
    "lookup-aborted-lease-expired", "lookup-canceled",
    "lookup-measured-out-of-tolerance", "lookup-measured-names-differ", "lookup-executed-without-measured",
    "evidence-positive-arm", "evidence-positive-arm-gripper", "evidence-stop-before-fence",
    "reply-evidence-seq-gap", "reply-evidence-adapter-1-1", "reply-evidence-stop-not-confirmed",
    "fence-ack-retire", "fence-ack-revoke", "fence-ack-retire-with-revoke-receipt", "fence-ack-seq-mismatch",
    "reply-fence-superseded",
    "rearm-attempt", "rearm-deadlines-not-increasing",
    "health-pulse",
    "request", "request-extra-key", "request-token-too-long", "reply-generic-error",
    "binding-arm", "binding-arm-gripper", "binding-gripper-only",
    "dispatch-arm-named", "dispatch-arm-joints", "dispatch-arm-pose", "dispatch-arm-relative", "dispatch-gripper",
    "dispatch-arm-pose-orientation-null", "dispatch-gripper-effort-null", "dispatch-valid-until-null",
    "dispatch-valid-until", "dispatch-valid-until-foreign-domain",
    "dispatch-valid-until-uncertainty-above-value", "dispatch-valid-until-missing-clock-domain",
    "dispatch-plan-only-top-level", "dispatch-missing-budget", "dispatch-move-to",
    "dispatch-arm-pose-orientation-3",
}
BAD_SEQ = ["0", "00", "01", "-1", "1.0", "1 "]
INVALID = {
    "describe-no-fence-cap", "lookup-arm-plan-only-with-measured", "lookup-gripper-plan-only-with-measured",
    "lookup-gripper-executed-without-measured", "lookup-measured-out-of-tolerance",
    "lookup-measured-names-differ", "lookup-executed-without-measured", "evidence-stop-before-fence",
    "fence-ack-retire-with-revoke-receipt", "fence-ack-seq-mismatch", "rearm-deadlines-not-increasing",
    "request-extra-key", "request-token-too-long", "binding-gripper-only",
    "dispatch-plan-only-top-level", "dispatch-missing-budget", "dispatch-move-to",
    "dispatch-arm-pose-orientation-3", "dispatch-valid-until-missing-clock-domain",
}
ERROR_DETAILS = {
    "reply-evidence-seq-gap": ("BACKEND_UNCONFIRMED", "SEQ_GAP"),
    "reply-evidence-adapter-1-1": ("BACKEND_UNCONFIRMED", "UNSTAMPED"),
    "reply-evidence-stop-not-confirmed": ("STOP_PENDING", None),
}


def _verdict(vec):
    try:
        value = parse_strict(vec["raw"].encode("utf-8"))
        SCHEMA.validate(vec["kind"], value)
        return True, value
    except WireError:
        return False, None


@pytest.mark.parametrize("vec", VECTORS, ids=lambda v: f"{v['kind']}:{v['name']}")
def test_vector_validates_as_declared(vec):
    ok, value = _verdict(vec)
    assert ok == vec["valid"]
    if vec["valid"]:
        assert vec["canonical"] == canonical(value)
    else:
        assert "canonical" not in vec


def test_vector_names_unique_and_complete():
    names = [v["name"] for v in VECTORS]
    assert len(names) == len(set(names))
    assert R54_NAMES <= set(names)
    for seq in BAD_SEQ:
        assert f"health-pulse-bad-seq-{seq!r}" in names


def test_declared_invalid_vectors():
    invalid = {v["name"] for v in VECTORS if not v["valid"]}
    assert INVALID <= invalid
    assert {v["name"]: v["valid"] for v in VECTORS if v["name"] in R54_NAMES} == {
        n: n not in INVALID for n in R54_NAMES}
    for seq in BAD_SEQ:
        assert f"health-pulse-bad-seq-{seq!r}" in invalid


def test_every_kind_has_a_valid_vector():
    covered = {v["kind"] for v in VECTORS if v["valid"]}
    assert set(SCHEMA.defs) - covered == set()


@pytest.mark.parametrize("name,expect", sorted(ERROR_DETAILS.items()))
def test_evidence_error_replies(name, expect):
    vec = next(v for v in VECTORS if v["name"] == name)
    error = json.loads(vec["raw"])["error"]
    assert (error["code"], error.get("detail")) == expect


def test_dispatch_kinds_and_request_alternative():
    assert {"Motion", "DispatchParams"} <= set(SCHEMA.defs)
    ops = [alt["fields"]["op"]["enum"][0] for alt in SCHEMA.defs["ArmRequest"]["one_of"]]
    assert sorted(ops) == sorted(["describe", "health", "dispatch", "lookup", "renew", "cancel", "retire",
                                  "revoke", "evidence", "rearm", "state"])
    kinds = [alt["fields"]["kind"]["enum"][0] for alt in SCHEMA.defs["Motion"]["one_of"]]
    assert kinds == ["arm_named", "arm_joints", "arm_pose", "arm_relative", "gripper"]
    assert "plan_only" not in SCHEMA.defs["DispatchParams"]["fields"]


def test_dispatch_vectors_cover_every_motion_kind():
    covered = {json.loads(v["raw"])["motion"]["kind"] for v in VECTORS
               if v["kind"] == "DispatchParams" and v["valid"]}
    assert covered == {"arm_named", "arm_joints", "arm_pose", "arm_relative", "gripper"}


def test_schema_kinds_of_the_brief():
    assert {
        "Binding", "SourceTime", "HealthPulse", "LookupParams", "RenewParams", "CancelParams", "EvidenceParams",
        "FenceRequest", "FenceAck", "FenceSuperseded", "RearmAttempt", "RearmParams", "RearmResult", "Plan",
        "Measured", "GripperMeasured", "MotionRecord", "SystemRole", "JointRole", "GripperRole", "StopEnvelope",
        "Describe", "StateValue", "ArmError", "ArmRequest", "ArmReply", "EmptyParams",
    } <= set(SCHEMA.defs)


def _resolve(spec, dotted):
    """Walk a check path through required ``fields`` only (in every ``one_of`` alternative): an optional field
    inside a check is a schema bug."""
    specs = [spec]
    for part in dotted.split("."):
        nxt = []
        for sp in specs:
            for leaf in _leaves(sp):
                assert part in leaf.get("fields", {}), f"check path {dotted!r}: {part!r} is not a required field"
                nxt.append(leaf["fields"][part])
        specs = nxt


def _leaves(spec):
    if "ref" in spec:
        yield from _leaves(SCHEMA.defs[spec["ref"]])
    elif "one_of" in spec:
        for alt in spec["one_of"]:
            yield from _leaves(alt)
    else:
        yield spec


def _specs(spec):
    yield spec
    for alt in spec.get("one_of", ()):
        yield from _specs(alt)
    for group in ("fields", "optional"):
        for sub in spec.get(group, {}).values():
            yield from _specs(sub)
    for key in ("map", "list"):
        if key in spec:
            yield from _specs(spec[key])


def test_no_optional_field_inside_a_check():
    n = 0
    for spec in (s for top in SCHEMA.defs.values() for s in _specs(top)):
        for check in spec.get("checks", ()):
            n += 1
            for path in check[1:]:
                _resolve(spec, path)
    assert n > 10


@pytest.mark.parametrize("path", [SCHEMA_PATH, VECTORS_PATH], ids=lambda p: p.name)
def test_sha256_files_match(path):
    sha = path.with_name(path.name + ".sha256")
    assert sha.read_text(encoding="ascii") == f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"


def test_generator_check_passes():
    done = subprocess.run([sys.executable, str(TOOL), "--check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_versions_entry():
    entry = load_versions()["arm_exec"]
    assert entry.version == (2, 0) and entry.owner == "dora-moveit" and entry.doc == "docs/ARM_EXEC.md"
    assert entry.fingerprint == fingerprint(SCHEMA.field_paths())
    assert (REPO / entry.doc).is_file()


def _tool(monkeypatch, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("arm_exec_vectors_tool", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    schema = tmp_path / "arm_exec_v2.schema.json"
    vectors = tmp_path / "test_vectors" / "arm_exec_v2.json"
    vectors.parent.mkdir()
    schema.write_bytes(SCHEMA_PATH.read_bytes())
    monkeypatch.setattr(tool, "SCHEMA_PATH", schema)
    monkeypatch.setattr(tool, "VECTORS_PATH", vectors)
    assert tool.main(["tool"]) == 0
    assert tool.main(["tool", "--check"]) == 0
    return tool, schema


def test_check_fails_when_the_schema_is_not_in_canonical_layout(monkeypatch, tmp_path):
    tool, schema = _tool(monkeypatch, tmp_path)
    schema.write_bytes(json.dumps(json.loads(schema.read_bytes()), indent=4, sort_keys=True).encode() + b"\n")
    # re-pin the schema's SHA-256 to the re-indented bytes: only the layout check can fail now
    sha = schema.with_name(schema.name + ".sha256")
    sha.write_bytes(f"{hashlib.sha256(schema.read_bytes()).hexdigest()}  {schema.name}\n".encode())
    assert tool.main(["tool", "--check"]) == 1
    assert tool.main(["tool"]) == 1  # a write run refuses to pin a schema that is not in canonical layout


def test_check_compares_bytes_not_text(monkeypatch, tmp_path):
    tool, schema = _tool(monkeypatch, tmp_path)
    vectors = tool.VECTORS_PATH
    vectors.write_bytes(vectors.read_bytes().replace(b"\n", b"\r\n"))
    assert tool.main(["tool", "--check"]) == 1  # a text comparison would read both as equal
    assert tool.main(["tool"]) == 0
    assert b"\r" not in vectors.read_bytes()
    assert tool.main(["tool", "--check"]) == 0
