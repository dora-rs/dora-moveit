"""Plan request ids: the optional ``request_id`` / ``execute`` fields and the messages that carry them."""

import json

import pyarrow as pa
import pytest

from dora_moveit.motion_planner.plan_ids import PlanIds, error_status, plan_ids, trajectory_metadata, with_ids


def test_absent_ids_mean_today():
    assert plan_ids({"start": [0], "goal": [1]}) == PlanIds(None, True)


def test_none_request_id_is_absent():
    assert plan_ids({"request_id": None}) == PlanIds(None, True)


def test_ids_are_read():
    assert plan_ids({"request_id": 7, "execute": False}) == PlanIds(7, False)


@pytest.mark.parametrize("bad", [{"request_id": "7"}, {"request_id": -1}, {"request_id": True},
                                 {"request_id": 1.5}, {"execute": "false"}, {"execute": 0}])
def test_bad_ids_are_refused(bad):
    with pytest.raises(ValueError):
        plan_ids(bad)


def test_trajectory_metadata():
    assert trajectory_metadata(50, 6, PlanIds(None, True)) == {"num_waypoints": 50, "num_joints": 6, "execute": True}
    assert trajectory_metadata(50, 6, PlanIds(9, False))["request_id"] == 9


def test_status_with_ids():
    status = {"success": True}
    assert with_ids(status, PlanIds(9, False)) == {"success": True, "request_id": 9, "execute": False}
    assert status == {"success": True}
    assert with_ids(status, PlanIds(None, True)) == {"success": True, "request_id": None, "execute": True}


# ------------------------------------------------------------ a planner's failure status carries the ids it read


class _FakeNode:
    """A dora node stand-in for a planner's main loop: yields the given events and records the plan_status sent."""

    def __init__(self, events):
        self._events = list(events)
        self.statuses = []

    def __iter__(self):
        return iter(self._events)

    def send_output(self, output_id, value, metadata=None):
        if output_id == "plan_status":
            self.statuses.append(json.loads(bytes(value.to_pylist()).decode("utf-8")))


def _request_event(payload):
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    return {"type": "INPUT", "id": "plan_request", "value": pa.array(list(data), type=pa.uint8())}


class _FailingPlanner:
    """Stands in for the OMPL PlannerOperator: planning raises."""

    def __init__(self):
        self.plan_count = 0

    def process_plan_request(self, request):
        self.plan_count += 1
        raise RuntimeError("planner broke")


def _run_planner(name, monkeypatch, events):
    import importlib

    mod = importlib.import_module(f"dora_moveit.motion_planner.{name}")
    node = _FakeNode(events)
    monkeypatch.setattr(mod, "Node", lambda: node)
    if hasattr(mod, "PlannerOperator"):
        monkeypatch.setattr(mod, "PlannerOperator", _FailingPlanner)
    mod.main()
    return node.statuses


PLANNERS = ["planner_simple_op", "planner_ompl_with_collision_op"]


@pytest.mark.parametrize("name", PLANNERS)
def test_failure_after_the_ids_were_read_carries_them(name, monkeypatch):
    # the simple planner fails on the missing goal, the stand-in OMPL planner on any request
    (status,) = _run_planner(name, monkeypatch, [_request_event({"start": [0.0, 0.0], "request_id": 7,
                                                                 "execute": False})])
    assert status["success"] is False and status["message"]
    assert status["request_id"] == 7 and status["execute"] is False


@pytest.mark.parametrize("name", PLANNERS)
@pytest.mark.parametrize("payload", [b"not json", {"start": [0.0], "goal": [1.0], "request_id": "7"}])
def test_failure_before_the_ids_were_read_carries_none(name, monkeypatch, payload):
    (status,) = _run_planner(name, monkeypatch, [_request_event(payload)])
    assert status["success"] is False and status["message"]
    assert "request_id" not in status and "execute" not in status


def test_error_status():
    assert error_status(3, "no path") == {"plan_id": 3, "success": False, "message": "no path"}
    assert error_status(3, "no path", PlanIds(9, False)) == {"plan_id": 3, "success": False, "message": "no path",
                                                            "request_id": 9, "execute": False}
