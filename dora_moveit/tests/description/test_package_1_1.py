"""Package manifest 1.1: provides.adapters, apps, fragments, flows."""

import shutil
from pathlib import Path

import pytest
import yaml

from dora_moveit.description.package import MANIFEST_FILE, PackageError, load_package

FIXTURES = Path(__file__).parent / "fixtures"

PROVIDES_1_1 = {
    "adapters": {
        "ref_fake": {"arm": "ref_arm", "kind": "fake", "mode": "setpoint", "path": "nodes/adapter.py",
                     "env": {"REF_BUS": "fake"}, "inputs": {"tick": "dora/timer/millis/20"},
                     "tolerances": {"arrival_tolerance": 0.04}, "pinned": ["REF_ENABLE"]},
        "ref_sim": {"arm": "ref_arm", "kind": "sim", "mode": "trajectory", "module": "ref_pkg.sim",
                    "model": "build/ref_arm.xml", "model_build": "python tools/build.py",
                    "env": {"MODEL_NAME": "@MODEL@"}},
        "ref_read": {"arm": "ref_arm", "kind": "read", "path": "nodes/adapter.py",
                     "env": {"REF_ENABLE": "0"}, "outputs": ["extra"]},
    },
    "apps": {
        "moves": {"path": "apps/moves.py", "uses": ["move_group"],
                  "vars": {"APP_SCALE": {"default": "1.0"}, "APP_PROBE": {"default": "0", "values": ["0", "1"]}}},
        "show": {"path": "apps/show.py"},
    },
    "fragments": {"extra": "fragments/extra.yml"},
    "flows": {
        "ref_fake": {"adapter": "ref_fake", "app": "moves"},
        "ref_sim": {"adapter": "ref_sim", "app": "moves", "planner": "ompl", "set": {"APP_PROBE": "1"},
                    "fragments": ["extra"]},
        "ref_read": {"adapter": "ref_read", "app": "show", "backbone": "none"},
    },
}


def make_pkg(tmp_path, version="1.1", provides_extra=None):
    root = tmp_path / "pkg"
    shutil.copytree(FIXTURES / "pkg_ok", root)
    for rel in ("nodes/adapter.py", "apps/moves.py", "apps/show.py", "fragments/extra.yml"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("")
    p = root / MANIFEST_FILE
    data = yaml.safe_load(p.read_text())
    data["manifest_version"] = version
    if provides_extra:
        data["provides"].update(provides_extra)
    p.write_text(yaml.safe_dump(data))
    return root


@pytest.fixture
def pkg_1_1(tmp_path):
    import copy
    return make_pkg(tmp_path, provides_extra=copy.deepcopy(PROVIDES_1_1))


@pytest.fixture
def pkg_1_0(tmp_path):
    return make_pkg(tmp_path, version="1.0")


def patch_manifest(root, patch):
    p = root / MANIFEST_FILE
    data = yaml.safe_load(p.read_text())
    for dotted, value in patch.items():
        *parents, last = dotted.split(".")
        node = data["provides"]
        for key in parents:
            node = node[key]
        if value is None:
            node.pop(last, None)
        else:
            node[last] = value
    p.write_text(yaml.safe_dump(data))


def test_1_1_manifest_loads_adapters_apps_flows(pkg_1_1):
    p = load_package(pkg_1_1)
    assert p.adapters["ref_fake"].kind == "fake" and p.adapters["ref_fake"].mode == "setpoint"
    assert p.apps["moves"].vars["APP_PROBE"].default == "0"
    assert p.apps["moves"].vars["APP_PROBE"].values == ("0", "1")
    assert p.apps["moves"].vars["APP_SCALE"].values is None
    assert p.flows["ref_fake"].backbone == "full" and p.flows["ref_fake"].planner == "simple"
    assert p.flows["ref_sim"].planner == "ompl" and p.flows["ref_sim"].fragments == ("extra",)
    assert p.fragments["extra"] == (pkg_1_1 / "fragments" / "extra.yml").resolve()
    a = p.adapters["ref_fake"]
    assert a.path == (pkg_1_1 / "nodes" / "adapter.py").resolve() and a.module is None
    assert a.tolerances == {"arrival_tolerance": 0.04} and a.pinned == ("REF_ENABLE",)
    assert a.inputs == {"tick": "dora/timer/millis/20"} and a.args == "" and a.outputs == ()
    s = p.adapters["ref_sim"]
    assert s.module == "ref_pkg.sim" and s.path is None
    assert s.model == (pkg_1_1 / "build" / "ref_arm.xml").resolve()  # need not exist
    assert s.model_build == "python tools/build.py"
    assert p.adapters["ref_read"].mode is None and p.adapters["ref_read"].outputs == ("extra",)
    assert p.apps["moves"].uses == ("move_group",) and p.apps["show"].uses == ()


def test_1_0_manifest_still_loads(pkg_1_0):
    p = load_package(pkg_1_0)
    assert p.adapters == {} and p.apps == {} and p.fragments == {} and p.flows == {}


@pytest.mark.parametrize("patch,msg", [
    ({"adapters.ref_fake.kind": "virtual"}, "kind"),
    ({"adapters.ref_fake.mode": "stream"}, "mode"),
    ({"adapters.ref_read.mode": "setpoint"}, "mode"),
    ({"adapters.ref_fake.module": "x.y"}, "both path and module"),
    ({"adapters.ref_fake.path": None}, "path or module"),
    ({"adapters.ref_fake.arm": "no_arm"}, "no_arm"),
    ({"adapters.ref_sim.model": None}, "model"),
    ({"adapters.ref_fake.tolerances": {"arrival_tol": 0.1}}, "arrival_tol"),
    ({"adapters.ref_fake.tolerances": {"arrival_tolerance": 0}}, "arrival_tolerance"),
    ({"adapters.ref_fake.tolerances": {"arrival_tolerance": float("inf")}}, "arrival_tolerance"),
    ({"adapters.ref_fake.tolerances": {"arrival_tolerance": "0.1"}}, "arrival_tolerance"),
    ({"adapters.ref_fake.path": "../outside.py"}, "outside the package"),
    ({"adapters.ref_fake.path": "nodes/missing.py"}, "does not exist"),
    ({"adapters.ref_fake.bogus": 1}, "bogus"),
    ({"adapters.ref_fake.env": {"A": 1}}, "env"),
    ({"apps.moves.uses": ["nav_stack"]}, "nav_stack"),
    ({"apps.moves.path": "apps/missing.py"}, "does not exist"),
    ({"apps.moves.vars": {"APP_X": {"default": "9", "values": ["0", "1"]}}}, "APP_X"),
    ({"fragments.extra": "fragments/missing.yml"}, "does not exist"),
    ({"flows.ref_fake.set": {"NOT_DECLARED": "1"}}, "NOT_DECLARED"),
    ({"flows.ref_fake.set": {"APP_PROBE": "7"}}, "APP_PROBE"),
    ({"flows.ref_fake.backbone": "half"}, "backbone"),
    ({"flows.ref_fake.planner": "rrt"}, "planner"),
    ({"flows.ref_fake.adapter": "nope"}, "nope"),
    ({"flows.ref_fake.app": "nope"}, "nope"),
    ({"flows.ref_fake.fragments": ["nope"]}, "nope"),
    ({"flows.ref_read.backbone": "none", "flows.ref_read.adapter": "ref_fake"}, "backbone none"),
])
def test_bad_1_1_fields_are_named(pkg_1_1, patch, msg):
    patch_manifest(pkg_1_1, patch)
    with pytest.raises(PackageError) as e:
        load_package(pkg_1_1)
    assert msg in str(e.value) and MANIFEST_FILE in str(e.value)


def test_unknown_provides_key_still_rejected(pkg_1_1):
    patch_manifest(pkg_1_1, {"drivers": {}})
    with pytest.raises(PackageError, match="provides.drivers"):
        load_package(pkg_1_1)


def test_manifest_1_2_rejected_with_version_message(pkg_1_1):
    p = pkg_1_1 / MANIFEST_FILE
    data = yaml.safe_load(p.read_text())
    data["manifest_version"] = "1.3"
    data["provides"]["adapters"]["ref_fake"]["kind"] = "virtual"  # must not be looked at
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(PackageError) as e:
        load_package(pkg_1_1)
    assert "this dora-moveit reads manifest 1.2" in str(e.value) and "virtual" not in str(e.value)
