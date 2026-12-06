"""Optional ids on plan requests: ``request_id`` (a non-negative int) and ``execute`` (a bool, default true).

A planner copies them onto its ``plan_status`` and onto the ``trajectory`` metadata, so the executor can drop a
trajectory whose id was cancelled and ignore one that was only asked for as a plan. A request without them behaves
as it always did.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PlanIds:
    request_id: Optional[int]
    execute: bool


def plan_ids(request: dict) -> PlanIds:
    """The ids of a plan request; ``ValueError`` when a present field is malformed."""
    request_id = request.get("request_id")
    if request_id is not None and (isinstance(request_id, bool) or not isinstance(request_id, int)
                                   or request_id < 0):
        raise ValueError(f"request_id must be an integer >= 0, got {request_id!r}")
    execute = request.get("execute", True)
    if not isinstance(execute, bool):
        raise ValueError(f"execute must be a boolean, got {execute!r}")
    return PlanIds(request_id, execute)


def trajectory_metadata(num_waypoints: int, num_joints: int, ids: PlanIds) -> dict:
    meta = {"num_waypoints": num_waypoints, "num_joints": num_joints, "execute": ids.execute}
    if ids.request_id is not None:
        meta["request_id"] = ids.request_id
    return meta


def with_ids(status: dict, ids: PlanIds) -> dict:
    return {**status, "request_id": ids.request_id, "execute": ids.execute}


def error_status(plan_id: int, message: str, ids: Optional[PlanIds] = None) -> dict:
    """The ``plan_status`` of a request that failed: with the request's ids when they were read (``ids``), without
    them when they were not (the request could not be read, or a field was malformed)."""
    status = {"plan_id": plan_id, "success": False, "message": message}
    return status if ids is None else with_ids(status, ids)
