# SPDX-License-Identifier: Apache-2.0
"""Bounded index for byte-aligned SafeTensors. Offsets refer to this open file."""
from dataclasses import dataclass
import json
import os
import struct

SIZES = {"BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "BF16": 2}
SIZES.update({f"{t}{n}": n//8 for t in "UIF" for n in (8,16,32,64)
              if t != "F" or n != 8})
PACKED = {"F16": "f16", "BF16": "bf16", "F8_E4M3": "e4m3fn", "F8_E5M2": "e5m2"}


@dataclass(frozen=True)
class Entry:
    dtype: str
    shape: tuple
    count: int
    offset: int


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def natural(x):
    return type(x) is int and 0 <= x < (1 << 63)


def index(file):
    size = os.fstat(file.fileno()).st_size
    file.seek(0)
    if size < 8:
        raise ValueError("missing header")
    length, = struct.unpack("<Q", file.read(8))
    if length > min(16 << 20, size-8):
        raise ValueError("oversized or truncated header")
    raw = file.read(length)
    if not raw.startswith(b"{"):
        raise ValueError("invalid header")
    try:
        table = json.loads(raw.decode("utf8"), object_pairs_hook=unique)
    except RecursionError as exc:
        raise ValueError("excessive nesting") from exc
    meta = table.pop("__metadata__", {})
    if not isinstance(meta, dict) or not all(isinstance(s, str) for s in meta.values()):
        raise ValueError("invalid metadata")
    entries, spans = {}, []
    for name, desc in table.items():
        if not isinstance(desc, dict) or set(desc) != {"dtype","shape","data_offsets"}:
            raise ValueError("invalid tensor descriptor")
        dtype, shape, offsets = desc["dtype"], desc["shape"], desc["data_offsets"]
        if not isinstance(dtype, str) or dtype not in SIZES:
            raise ValueError("unsupported tensor type")
        if not isinstance(shape, list) or len(shape) > 64 or not all(map(natural, shape)):
            raise ValueError("invalid shape")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(map(natural, offsets)):
            raise ValueError("invalid offsets")
        start, end = offsets
        count = 1
        for d in shape:
            count *= max(1, d)
            if count > (2**63-1)//SIZES[dtype]:
                raise ValueError("shape overflow")
        if 0 in shape:
            count = 0
        if end-start != count*SIZES[dtype]:
            raise ValueError("incorrect tensor extent")
        entries[name] = Entry(dtype, tuple(shape), count, 8+length+start)
        spans.append((start, end))
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("gap or overlap")
        cursor = end
    if cursor != size-8-length:
        raise ValueError("incorrect data length")
    return entries
