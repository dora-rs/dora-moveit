import pytest

from dora_moveit.arm_exec.codec import (
    Schema,
    WireError,
    canonical,
    load_schema,
    parse_strict,
    u64,
    u64_str,
)

# ---- parse_strict -------------------------------------------------------


def test_parse_ok():
    assert parse_strict(b'{"a":[1,2.5,"x",null,true]}') == {"a": [1, 2.5, "x", None, True]}


def test_duplicate_key_depth3():
    with pytest.raises(WireError):
        parse_strict(b'{"a":{"b":{"c":1,"c":2}}}')


def test_depth_limit():
    parse_strict(b"[" * 64 + b"]" * 64)
    with pytest.raises(WireError):
        parse_strict(b"[" * 65 + b"]" * 65)
    with pytest.raises(WireError):
        parse_strict(b"[" * 30000 + b"]" * 30000)


def test_size_limit():
    ok = b'"' + b"a" * 65505 + b'"'
    assert len(ok) == 65507
    parse_strict(ok)
    with pytest.raises(WireError):
        parse_strict(b'"' + b"a" * 65506 + b'"')


@pytest.mark.parametrize(
    "raw",
    [b'{"a":NaN}', b"Infinity", b"-Infinity", b"1e999", b"\xff", b"", b"{} x", b'"\\ud800"', b"\xef\xbb\xbf{}"],
)
def test_parse_refused(raw):
    with pytest.raises(WireError):
        parse_strict(raw)


def test_parse_rejects_non_bytes():
    with pytest.raises(WireError):
        parse_strict("{}")  # type: ignore[arg-type]


def test_canonical():
    assert canonical({"b": 1, "a": ["x", None]}) == '{"a":["x",null],"b":1}'
    with pytest.raises(WireError):
        canonical({"a": float("nan")})


# ---- u64 ----------------------------------------------------------------


def test_u64():
    assert u64("0") == 0
    assert u64("18446744073709551615") == 2**64 - 1
    for bad in ["01", "-1", "18446744073709551616", "", "+1", "1.0", " 1", "1\n", "١", 1, True, None]:
        with pytest.raises(WireError):
            u64(bad)  # type: ignore[arg-type]
    assert u64_str(5) == "5"
    assert u64_str(2**64 - 1) == "18446744073709551615"
    for bad in [-1, 2**64, True, "5"]:
        with pytest.raises(WireError):
            u64_str(bad)  # type: ignore[arg-type]


# ---- inline schema ------------------------------------------------------


def _ok(schema, kind, value):
    schema.validate(kind, value)


def _bad(schema, kind, value, needle=None):
    with pytest.raises(WireError) as e:
        schema.validate(kind, value)
    if needle:
        assert needle in str(e.value)


def test_u32():
    s = Schema({"K": {"fields": {"n": {"type": "u32"}}}})
    _ok(s, "K", {"n": 1})
    _ok(s, "K", {"n": 0})
    _ok(s, "K", {"n": 2**32 - 1})
    for bad in [-1, 1.0, True, 2**32, "1", None]:
        _bad(s, "K", {"n": bad}, "n")


def test_u32_bounds():
    s = Schema({"K": {"fields": {"n": {"type": "u32", "min": 1, "max": 5}}}})
    _ok(s, "K", {"n": 5})
    _bad(s, "K", {"n": 0})
    _bad(s, "K", {"n": 6})


def test_u64_type_in_schema():
    s = Schema({"K": {"fields": {"n": {"type": "u64", "min": 1}}}})
    _ok(s, "K", {"n": "1"})
    _bad(s, "K", {"n": "0"})
    _bad(s, "K", {"n": 1})
    _bad(s, "K", {"n": "01"})


def test_list():
    s = Schema({"K": {"fields": {"xs": {"list": {"type": "u32", "max": 9}, "min": 1, "max": 3}}}})
    _ok(s, "K", {"xs": [1]})
    _ok(s, "K", {"xs": [1, 2, 3]})
    _bad(s, "K", {"xs": []}, "xs")
    _bad(s, "K", {"xs": [1, 2, 3, 4]}, "xs")
    _bad(s, "K", {"xs": [1, 10]}, "xs.1")
    _bad(s, "K", {"xs": [1, "a"]}, "xs.1")
    _bad(s, "K", {"xs": {"0": 1}}, "xs")


def test_list_of_refs_and_path():
    s = Schema(
        {
            "P": {"fields": {"a": {"type": "bool"}}},
            "K": {"fields": {"xs": {"list": {"ref": "P"}, "min": 0, "max": 4}}},
        }
    )
    _ok(s, "K", {"xs": [{"a": True}, {"a": False}]})
    _bad(s, "K", {"xs": [{"a": True}, {"a": 1}]}, "xs.1.a")


def _within_schema():
    return Schema(
        {
            "K": {
                "checks": [["within", "a", "b", "tol"]],
                "fields": {
                    "a": {"map": {"type": "number"}, "max": 8},
                    "b": {"map": {"type": "number"}, "max": 8},
                    "tol": {"type": "number", "min": 0},
                },
            }
        }
    )


def test_within():
    s = _within_schema()
    _ok(s, "K", {"a": {"x": 1.0, "y": 2.0}, "b": {"x": 1.05, "y": 1.95}, "tol": 0.1})
    _ok(s, "K", {"a": {}, "b": {}, "tol": 0})
    _ok(s, "K", {"a": {"x": 1}, "b": {"x": 2}, "tol": 1})  # equality at exactly T passes
    _bad(s, "K", {"a": {"x": 1}, "b": {"y": 1}, "tol": 1}, "within")
    _bad(s, "K", {"a": {"x": 1, "y": 1}, "b": {"x": 1}, "tol": 1}, "within")
    _bad(s, "K", {"a": {"x": 1, "y": 1}, "b": {"x": 1, "y": 2 + 1e-9}, "tol": 1}, "within")
    _bad(s, "K", {"a": {"x": 0.0}, "b": {"x": 1.0 + 1e-9}, "tol": 1.0}, "within")


def test_within_bad_operands():
    s = Schema(
        {
            "K": {
                "checks": [["within", "a", "b", "t"]],
                "fields": {"a": {"type": "json"}, "b": {"type": "json"}, "t": {"type": "json"}},
            }
        }
    )
    _bad(s, "K", {"a": {"x": "s"}, "b": {"x": 1}, "t": 1})
    _bad(s, "K", {"a": {"x": True}, "b": {"x": 1}, "t": 1})
    _bad(s, "K", {"a": [1], "b": {"x": 1}, "t": 1})
    _bad(s, "K", {"a": {"x": 1}, "b": {"x": 1}, "t": "1"})
    _bad(s, "K", {"a": {"x": 1}, "b": {"x": 1}, "t": -1})


def test_one_of_exactly_one():
    s = Schema(
        {
            "K": {
                "one_of": [
                    {"type": "number"},
                    {"type": "u32"},
                    {"type": "null"},
                ]
            }
        }
    )
    _ok(s, "K", None)
    _ok(s, "K", 1.5)
    _bad(s, "K", 3)  # matches both number and u32
    _bad(s, "K", "x")


def test_missing_unknown_optional():
    s = Schema({"K": {"fields": {"a": {"type": "bool"}}, "optional": {"b": {"type": "text", "max": 3}}}})
    _ok(s, "K", {"a": True})
    _ok(s, "K", {"a": True, "b": "abc"})
    _bad(s, "K", {"a": True, "b": "abcd"}, "b")
    _bad(s, "K", {}, "a")
    _bad(s, "K", {"a": True, "z": 1}, "z")
    _bad(s, "K", [], "$")


def test_nested_path_message():
    s = Schema(
        {
            "In": {"fields": {"id": {"type": "id"}}},
            "K": {"fields": {"m": {"map": {"ref": "In"}, "max": 1}}},
        }
    )
    _ok(s, "K", {"m": {"k": {"id": "a.b:c-d_e"}}})
    _bad(s, "K", {"m": {"k": {"id": "a/b"}}}, "m.k.id")
    _bad(s, "K", {"m": {"k": {"id": ""}}}, "m.k.id")
    _bad(s, "K", {"m": {"k": {"id": "a" * 129}}}, "m.k.id")
    _ok(s, "K", {"m": {"k": {"id": "a" * 128}}})
    _bad(s, "K", {"m": {"k": {"id": "a"}, "j": {"id": "a"}}}, "m")


def test_scalar_types():
    def one(spec, good, bad):
        s = Schema({"K": spec})
        for g in good:
            _ok(s, "K", g)
        for b in bad:
            _bad(s, "K", b)

    one({"type": "number"}, [0, 1.5, -2], [True, "1", None])
    one({"type": "bool"}, [True, False], [1, 0, "true"])
    one({"type": "null"}, [None], [0, ""])
    one({"type": "text"}, ["", "x"], [1, None])
    one({"type": "json"}, [None, 1, {"a": [1]}], [])
    one({"type": "sha256"}, ["a" * 64], ["A" * 64, "a" * 63, "g" * 64, 1])
    one({"type": "number", "min": 0, "max": 1}, [0, 1, 0.5], [-0.1, 1.1])


def test_enum_json_equality():
    s = Schema({"K": {"enum": [2, True, "a"]}})
    _ok(s, "K", 2)
    _ok(s, "K", True)
    _ok(s, "K", "a")
    _bad(s, "K", 1)  # 1 == True in Python; not in JSON
    s2 = Schema({"K": {"enum": [2]}})
    _bad(s2, "K", True)
    _bad(s2, "K", 3)


def test_checks_eq_lt_le():
    s = Schema(
        {
            "K": {
                "checks": [["eq", "a", "b.c"], ["lt", "n", "m"], ["le", "m", "p"]],
                "fields": {
                    "a": {"type": "id"},
                    "b": {"fields": {"c": {"type": "id"}}},
                    "n": {"type": "u64"},
                    "m": {"type": "u64"},
                    "p": {"type": "u64"},
                },
            }
        }
    )
    good = {"a": "x", "b": {"c": "x"}, "n": "9", "m": "10", "p": "10"}
    _ok(s, "K", good)
    _bad(s, "K", dict(good, a="y"), "eq")
    _bad(s, "K", dict(good, n="10"), "lt")
    _bad(s, "K", dict(good, n="9", m="11"), "le")
    # numeric (not lexicographic) u64 comparison
    _ok(s, "K", dict(good, n="9", m="10", p="100"))


def test_unknown_kind_and_ref():
    s = Schema({"K": {"ref": "Nope"}})
    _bad(s, "Z", {})
    _bad(s, "K", {})


def test_field_paths():
    s = Schema(
        {
            "B": {"fields": {"id": {"type": "id"}}},
            "K": {
                "fields": {
                    "b": {"ref": "B"},
                    "m": {"map": {"ref": "B"}, "max": 2},
                    "xs": {"list": {"type": "u32"}, "min": 0, "max": 2},
                    "o": {"one_of": [{"type": "null"}, {"ref": "B"}]},
                },
                "optional": {"z": {"type": "bool"}},
            },
        }
    )
    paths = s.field_paths()
    assert isinstance(paths, tuple)
    for p in ["K.b", "K.b.id", "K.m", "K.m.*", "K.m.*.id", "K.xs", "K.xs.*", "K.o.id", "K.z", "B.id"]:
        assert p in paths, p
    assert len(paths) == len(set(paths))


def test_field_paths_recursive_ref_terminates():
    s = Schema({"T": {"fields": {"child": {"one_of": [{"type": "null"}, {"ref": "T"}]}}}})
    assert "T.child" in s.field_paths()


def test_load_schema_strict(tmp_path):
    p = tmp_path / "s.json"
    p.write_text('{"K":{"type":"bool"},"K":{"type":"null"}}')
    with pytest.raises(WireError):
        load_schema(p)



def test_huge_numbers_refused_by_parse():
    for raw in [b'{"x":1e400}', b'{"x":-1e400}', b'{"x":' + b"9" * 400 + b"}", b"-" + b"9" * 400, b"[1e999]"]:
        with pytest.raises(WireError):
            parse_strict(raw)
    assert parse_strict(b'{"x":' + b"9" * 300 + b"}")["x"] == int("9" * 300)


def test_within_never_leaks_overflow():
    s = _within_schema()
    big = 10**400
    for a, b, t in [
        ({"x": big}, {"x": 1.0}, 1),
        ({"x": 1.0}, {"x": -big}, 1),
        ({"x": big}, {"x": big}, 1),
        ({"x": 1}, {"x": 1}, big),
        ({"x": float("inf")}, {"x": float("inf")}, 1),
        ({"x": float("nan")}, {"x": 1.0}, 1),
    ]:
        _bad(s, "K", {"a": a, "b": b, "tol": t}, "within")
