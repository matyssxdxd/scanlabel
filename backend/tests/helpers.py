import struct

import numpy as np

from scanlabel.cache import layout


def decode_world(d, meta):
    """World coordinates of every cache point, from pos.bin and the tile table."""
    n = meta["points"]
    pos = np.fromfile(d / "pos.bin", np.uint16).reshape(n, 3).astype(np.float64)
    W = np.empty((n, 3))
    for t in meta["tiles"]:
        a, b = t["start"], t["start"] + t["count"]
        W[a:b] = np.asarray(meta["center"]) + np.asarray(t["origin"]) + pos[a:b] * t["step"]
    return W


def frames(*records):
    """Edit request body from (attr, start, bytes) records."""
    out = b""
    for attr, start, data in records:
        data = bytes(data)
        out += struct.pack("<B3xII", attr, start, len(data)) + data + b"\0" * ((-len(data)) % 4)
    return out


def perm(d, meta):
    return np.fromfile(d / "perm.bin", np.uint32)[: meta["points"]]


def set_flags(d, meta, idx, value):
    f = np.memmap(d / "flags.bin", np.uint8, "r+", shape=(meta["points"],))
    f[idx] = value
    f.flush()


def set_class(d, meta, idx, value):
    f = np.memmap(d / "class.bin", np.uint8, "r+", shape=(meta["points"],))
    f[idx] = value
    f.flush()


DELETED = layout.DELETED
