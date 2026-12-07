"""Strict JSON parsing and the small schema validator for arm-exec/2.

Pure layer: no dora, socket or time imports.

Schema vocabulary (a spec is a JSON object that may combine these keys):

* ``{"fields": {name: spec}, "optional": {name: spec}}``: typed object; unknown keys refused.
* ``{"ref": "Name"}``: another definition.
* ``{"one_of": [spec, ...]}``: exactly one alternative must match.
* ``{"enum": [json, ...]}``: JSON equality (``true`` never equals ``1``).
* ``{"map": spec, "max": n}``: object with arbitrary keys, values of ``spec``, at most ``n`` entries.
* ``{"list": spec, "min": n, "max": n}``: array, elements of ``spec``, length bounds.
* ``{"type": T, "min": n, "max": n}``: scalar types ``null id u64 u32 text json number sha256 bool``;
  ``min``/``max`` bound the value (``text``: UTF-8 byte length).
* ``{"checks": [[op, A, B], ...]}``: ``eq``/``lt``/``le`` on dotted paths, and
  ``["within", A, B, T]`` (maps A and B share one key set and every ``|A[k]-B[k]| <= T``).

Integers beyond float range are refused (by ``parse_strict`` and by the arithmetic checks), like NaN and Infinity.
"""

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import MAX_DATAGRAM, MAX_DEPTH

U64_MAX = 2**64 - 1
U32_MAX = 2**32 - 1

_U64_RE = re.compile(r"(?:0|[1-9][0-9]*)")
_ID_RE = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_SHA_RE = re.compile(r"[0-9a-f]{64}")


class WireError(ValueError):
    """A datagram, document or value violates the arm-exec/2 encoding."""


# ---- strict JSON ---------------------------------------------------------


def _pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise WireError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _constant(name):
    raise WireError(f"non-finite number {name}")


def _float(text):
    f = float(text)
    if not math.isfinite(f):
        raise WireError(f"non-finite number {text}")
    return f


def _int(text):
    n = int(text)
    try:
        float(n)
    except OverflowError:
        raise WireError("integer beyond float range") from None
    return n


def _scan_depth(text: str) -> None:
    depth = 0
    in_str = False
    esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                raise WireError(f"nesting deeper than {MAX_DEPTH}")
        elif ch in "]}":
            depth -= 1


def _check_strings(value: Any) -> None:
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise WireError("string is not valid Unicode (lone surrogate)") from None
    elif isinstance(value, list):
        for v in value:
            _check_strings(v)
    elif isinstance(value, dict):
        for k, v in value.items():
            _check_strings(k)
            _check_strings(v)


def _parse(raw: bytes, limit: Optional[int]) -> Any:
    if not isinstance(raw, (bytes, bytearray)):
        raise WireError("expected bytes")
    if limit is not None and len(raw) > limit:
        raise WireError(f"document is {len(raw)} bytes, limit {limit}")
    try:
        text = bytes(raw).decode("utf-8")
    except UnicodeDecodeError as e:
        raise WireError(f"invalid UTF-8: {e}") from None
    _scan_depth(text)
    try:
        value = json.loads(
            text,
            object_pairs_hook=_pairs,
            parse_constant=_constant,
            parse_float=_float,
            parse_int=_int,
        )
    except WireError:
        raise
    except (ValueError, RecursionError) as e:
        raise WireError(f"invalid JSON: {e}") from None
    _check_strings(value)
    return value


def parse_strict(raw: bytes) -> Any:
    """Parse one datagram: UTF-8, <= MAX_DATAGRAM, depth <= MAX_DEPTH, no duplicate keys, finite numbers."""
    return _parse(raw, MAX_DATAGRAM)


def canonical(value: Any) -> str:
    """Compact JSON with sorted keys."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError) as e:
        raise WireError(f"not canonicalisable: {e}") from None


def u64(text: str) -> int:
    """Canonical decimal string -> int in 0..2**64-1."""
    if not isinstance(text, str) or not _U64_RE.fullmatch(text):
        raise WireError(f"not a canonical u64 string: {text!r}")
    n = int(text)
    if n > U64_MAX:
        raise WireError(f"u64 out of range: {text}")
    return n


def u64_str(n: int) -> str:
    if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= U64_MAX:
        raise WireError(f"not a u64: {n!r}")
    return str(n)


# ---- schema --------------------------------------------------------------


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _finite(v: Any) -> bool:
    try:
        return _is_num(v) and math.isfinite(v)
    except OverflowError:
        return False


def _jeq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _is_num(a) and _is_num(b):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_jeq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_jeq(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def _join(path: str, key: Any) -> str:
    return str(key) if path == "$" else f"{path}.{key}"


def _bounds(spec: dict, n: Any, path: str, what: str) -> None:
    lo, hi = spec.get("min"), spec.get("max")
    if lo is not None and n < lo:
        raise WireError(f"{path}: {what} {n} below minimum {lo}")
    if hi is not None and n > hi:
        raise WireError(f"{path}: {what} {n} above maximum {hi}")


_MISSING = object()


def _lookup(value: Any, dotted: str, path: str) -> Any:
    cur = value
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise WireError(f"{path}: check path {dotted!r} is missing")
        cur = cur[part]
    return cur


def _ordered(v: Any, dotted: str, path: str) -> Any:
    if isinstance(v, str) and _U64_RE.fullmatch(v):
        return int(v)
    if _is_num(v):
        return v
    raise WireError(f"{path}: {dotted!r} is not comparable")


class Schema:
    def __init__(self, defs: dict):
        if not isinstance(defs, dict):
            raise WireError("schema must be an object")
        self.defs = defs

    # -- validation --

    def validate(self, kind: str, value: Any) -> None:
        if kind not in self.defs:
            raise WireError(f"unknown kind {kind!r}")
        self._spec(self.defs[kind], value, "$")

    def _spec(self, spec: Any, value: Any, path: str) -> None:
        if not isinstance(spec, dict):
            raise WireError(f"{path}: malformed schema spec")
        if "ref" in spec:
            name = spec["ref"]
            if name not in self.defs:
                raise WireError(f"{path}: unknown ref {name!r}")
            self._spec(self.defs[name], value, path)
        if "one_of" in spec:
            self._one_of(spec["one_of"], value, path)
        if "fields" in spec or "optional" in spec:
            self._object(spec, value, path)
        if "map" in spec:
            self._map(spec, value, path)
        if "list" in spec:
            self._list(spec, value, path)
        if "enum" in spec:
            if not any(_jeq(value, e) for e in spec["enum"]):
                raise WireError(f"{path}: {value!r} is not one of {spec['enum']!r}")
        if "type" in spec:
            self._scalar(spec, value, path)
        for check in spec.get("checks", ()):
            self._check(check, value, path)

    def _one_of(self, alts: List[dict], value: Any, path: str) -> None:
        matched = 0
        errors = []
        for alt in alts:
            try:
                self._spec(alt, value, path)
                matched += 1
            except WireError as e:
                errors.append(str(e))
        if matched == 1:
            return
        if matched:
            raise WireError(f"{path}: {matched} alternatives match, exactly one allowed")
        raise WireError(f"{path}: no alternative matches ({'; '.join(errors)})")

    def _object(self, spec: dict, value: Any, path: str) -> None:
        if not isinstance(value, dict):
            raise WireError(f"{path}: expected object")
        fields = spec.get("fields", {})
        optional = spec.get("optional", {})
        for k in value:
            if k not in fields and k not in optional:
                raise WireError(f"{_join(path, k)}: unknown field")
        for k, sub in fields.items():
            if k not in value:
                raise WireError(f"{_join(path, k)}: missing field")
            self._spec(sub, value[k], _join(path, k))
        for k, sub in optional.items():
            if k in value:
                self._spec(sub, value[k], _join(path, k))

    def _map(self, spec: dict, value: Any, path: str) -> None:
        if not isinstance(value, dict):
            raise WireError(f"{path}: expected object")
        if "max" in spec and len(value) > spec["max"]:
            raise WireError(f"{path}: {len(value)} entries above maximum {spec['max']}")
        if "min" in spec and len(value) < spec["min"]:
            raise WireError(f"{path}: {len(value)} entries below minimum {spec['min']}")
        for k, v in value.items():
            self._spec(spec["map"], v, _join(path, k))

    def _list(self, spec: dict, value: Any, path: str) -> None:
        if not isinstance(value, list):
            raise WireError(f"{path}: expected array")
        _bounds(spec, len(value), path, "length")
        for i, v in enumerate(value):
            self._spec(spec["list"], v, _join(path, i))

    def _scalar(self, spec: dict, value: Any, path: str) -> None:
        t = spec["type"]
        if t == "null":
            if value is not None:
                raise WireError(f"{path}: expected null")
        elif t == "bool":
            if not isinstance(value, bool):
                raise WireError(f"{path}: expected bool")
        elif t == "json":
            pass
        elif t == "number":
            if not _is_num(value):
                raise WireError(f"{path}: expected number")
            _bounds(spec, value, path, "value")
        elif t == "u32":
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= U32_MAX:
                raise WireError(f"{path}: expected u32 integer")
            _bounds(spec, value, path, "value")
        elif t == "u64":
            try:
                n = u64(value)
            except WireError as e:
                raise WireError(f"{path}: {e}") from None
            _bounds(spec, n, path, "value")
        elif t == "id":
            if not isinstance(value, str) or not _ID_RE.fullmatch(value):
                raise WireError(f"{path}: expected id of 1-128 characters [A-Za-z0-9_.:-]")
        elif t == "text":
            if not isinstance(value, str):
                raise WireError(f"{path}: expected text")
            _bounds(spec, len(value.encode("utf-8")), path, "byte length")
        elif t == "sha256":
            if not isinstance(value, str) or not _SHA_RE.fullmatch(value):
                raise WireError(f"{path}: expected lowercase hex sha256")
        else:
            raise WireError(f"{path}: unknown type {t!r}")

    def _check(self, check: list, value: Any, path: str) -> None:
        op = check[0]
        if op == "within":
            self._within(check, value, path)
            return
        _, pa, pb = check
        a, b = _lookup(value, pa, path), _lookup(value, pb, path)
        if op == "eq":
            if not _jeq(a, b):
                raise WireError(f"{path}: check eq failed: {pa} != {pb}")
            return
        if op not in ("lt", "le"):
            raise WireError(f"{path}: unknown check {op!r}")
        x, y = _ordered(a, pa, path), _ordered(b, pb, path)
        if (op == "lt" and not x < y) or (op == "le" and not x <= y):
            raise WireError(f"{path}: check {op} failed: {pa} vs {pb}")

    def _within(self, check: list, value: Any, path: str) -> None:
        _, pa, pb, pt = check
        a, b, t = _lookup(value, pa, path), _lookup(value, pb, path), _lookup(value, pt, path)
        for name, m in ((pa, a), (pb, b)):
            if not isinstance(m, dict) or not all(_finite(v) for v in m.values()):
                raise WireError(f"{path}: check within: {name} is not a map of numbers")
        if not _finite(t) or t < 0:
            raise WireError(f"{path}: check within: {pt} is not a non-negative number")
        if a.keys() != b.keys():
            raise WireError(f"{path}: check within failed: {pa} and {pb} have different keys")
        for k in a:
            try:
                far = abs(a[k] - b[k]) > t
            except OverflowError:
                raise WireError(f"{path}: check within: {k!r} is beyond float range") from None
            if far:
                raise WireError(f"{path}: check within failed at {k!r}: |{pa}-{pb}| > {pt}")

    # -- introspection --

    def field_paths(self) -> Tuple[str, ...]:
        """Every dotted path of every definition, prefixed by its kind (map/list elements are ``*``)."""
        out: Dict[str, None] = {}
        for kind, spec in self.defs.items():
            self._walk(spec, kind, (kind,), out)
        return tuple(out)

    def _walk(self, spec: dict, prefix: str, stack: Tuple[str, ...], out: Dict[str, None]) -> None:
        if "ref" in spec:
            name = spec["ref"]
            if name not in self.defs:
                raise WireError(f"{prefix}: unknown ref {name!r}")
            if name not in stack:
                self._walk(self.defs[name], prefix, stack + (name,), out)
        for alt in spec.get("one_of", ()):
            self._walk(alt, prefix, stack, out)
        for group in ("fields", "optional"):
            for k, sub in spec.get(group, {}).items():
                p = f"{prefix}.{k}"
                out[p] = None
                self._walk(sub, p, stack, out)
        for key in ("map", "list"):
            if key in spec:
                p = f"{prefix}.*"
                out[p] = None
                self._walk(spec[key], p, stack, out)


def load_schema(path: Path) -> Schema:
    """Load a schema file with the strict parser (no datagram size limit)."""
    return Schema(_parse(Path(path).read_bytes(), None))
