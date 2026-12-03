import json

import pyarrow as pa


def encode_raw(obj) -> pa.Array:
    """A contract message from a plain dict, without going through the codec (to build malformed ones)."""
    return pa.array(list(json.dumps(obj).encode("utf-8")), type=pa.uint8())
