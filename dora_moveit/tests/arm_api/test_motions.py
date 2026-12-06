from dora_moveit.arm_api.motions import MotionBook, MotionRecord


def test_finish_is_final():
    r = MotionRecord("m1", "move_named", "arm", 0.0)
    assert r.finish("CANCELED", "user") is True
    assert r.finish("SUCCEEDED") is False
    assert (r.state, r.reason, r.phase) == ("CANCELED", "user", "done")


def test_record_as_dict():
    r = MotionRecord("m1", "move_named", "arm", 10.0)
    d = r.as_dict(11.5)
    assert set(d) == {"motion_id", "cmd", "resource", "state", "phase", "plan_only", "executed", "reason", "age_s"}
    assert d["age_s"] == 1.5
    r.plan = {"duration_s": 1.0}
    r.handle = object()
    assert r.as_dict(11.5)["plan"] == {"duration_s": 1.0} and "handle" not in r.as_dict(11.5)
    g = MotionRecord("g1", "gripper", "gripper", 0.0, result="blocked")
    assert g.as_dict(1.0)["result"] == "blocked"


def test_book_keeps_the_last_32():
    book = MotionBook()
    recs = [MotionRecord(f"m{i}", "move_named", "arm", 0.0) for i in range(33)]
    for r in recs:
        r.finish("SUCCEEDED") if r is not recs[-1] else None
        book.add(r)
    assert book.get("m0") is None and book.get("m32") is recs[-1] and book.get("m1") is recs[1]
    assert book.active("arm") is recs[-1] and book.active_records() == [recs[-1]]
    g = MotionRecord("g", "gripper", "gripper", 0.0)
    book.add(g)
    g.finish("SUCCEEDED", result="reached")
    assert book.latest("gripper") is g and book.active("gripper") is None
    assert book.latest("arm") is recs[-1]


def test_default_ids_are_unique():
    book = MotionBook()
    assert book.new_default_id(123456789) == "m23456789"
    book.add(MotionRecord("m23456789", "move_named", "arm", 0.0))
    assert book.new_default_id(123456789) == "m23456789-2"


def test_active_record_survives_eviction():
    book = MotionBook()
    arm = MotionRecord("arm1", "move_named", "arm", 0.0)
    book.add(arm)
    for i in range(40):
        g = MotionRecord(f"g{i}", "gripper", "gripper", 0.0)
        g.finish("SUCCEEDED", result="reached")
        book.add(g)
    assert book.active("arm") is arm and book.get("arm1") is arm
    assert book.get("g0") is None and book.get("g39") is not None
    assert len(book._records) == 32
