"""Plan request ids: the optional ``request_id`` / ``execute`` fields and the messages that carry them."""

import pytest

from dora_moveit.motion_planner.plan_ids import PlanIds, plan_ids, trajectory_metadata, with_ids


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
