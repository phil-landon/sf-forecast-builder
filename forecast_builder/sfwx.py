"""The SFWX forecast file format (version 2): write and read.

A file is the 4 bytes b"SFWX", a little-endian uint16 version (2), a
uint32 header length, a JSON header, then one block of int16 values per
layer. Each block holds [times][rows][cols], rows from south to north and
columns from west to east. A value v means v * scale in the layer's
units; -32768 means "no data". With "encoding": "delta" each row is
stored as its first value followed by square-to-square changes, skipping
missing squares, which zips much smaller. See docs/FORMAT.md.
"""

import json
import struct

import numpy as np

MAGIC = b"SFWX"
VERSION = 2
MISSING = -32768


def delta_rows(stack):
    """Store each row as its first value then square-to-square changes,
    skipping missing squares."""
    out = stack.astype(np.int32).copy()
    prev = np.zeros(stack.shape[:-1], dtype=np.int32)
    have_prev = np.zeros(stack.shape[:-1], dtype=bool)
    for c in range(stack.shape[-1]):
        col = stack[..., c].astype(np.int32)
        ok = col != MISSING
        d = np.where(have_prev, col - prev, col)
        out[..., c] = np.where(ok, d, MISSING)
        prev = np.where(ok, col, prev)
        have_prev |= ok
    good = out[out != MISSING]
    if good.size and (good.min() <= MISSING or good.max() > 32767):
        raise ValueError("Change between squares too big for delta encoding")
    return out.astype("<i2")


def undelta_rows(stack):
    """The opposite of delta_rows (used by the tests and by readers)."""
    out = np.full(stack.shape, MISSING, dtype=np.int32)
    prev = np.zeros(stack.shape[:-1], dtype=np.int32)
    have_prev = np.zeros(stack.shape[:-1], dtype=bool)
    for c in range(stack.shape[-1]):
        col = stack[..., c].astype(np.int32)
        ok = col != MISSING
        v = np.where(have_prev, prev + col, col)
        out[..., c] = np.where(ok, v, MISSING)
        prev = np.where(ok, v, prev)
        have_prev |= ok
    return out.astype("<i2")


def pack(header, layers):
    """One SFWX file. [layers] is a list of (name, units, scale, grid,
    cube), cube an int16 array [times][rows][cols]; [header] must hold
    "hours" with one entry per time."""
    entries, blobs, offset = [], [], 0
    for name, units, scale, grid, cube in layers:
        if cube.shape[0] != len(header["hours"]):
            raise ValueError("%s has %d times, header %d" % (name, cube.shape[0], len(header["hours"])))
        if cube.shape[1:] != (grid["rows"], grid["cols"]):
            raise ValueError("%s grid does not match its values" % name)
        blob = delta_rows(np.ascontiguousarray(cube)).tobytes()
        entries.append({"name": name, "units": units, "scale": scale, "grid": grid,
                        "offset": offset, "bytes": len(blob), "encoding": "delta"})
        blobs.append(blob)
        offset += len(blob)
    head = json.dumps(dict(header, layers=entries), separators=(",", ":")).encode()
    return MAGIC + struct.pack("<HI", VERSION, len(head)) + head + b"".join(blobs)


def unpack(data):
    """(header, {name: float array [times][rows][cols] with NaN for no
    data}) from an SFWX file's bytes."""
    if data[:4] != MAGIC:
        raise ValueError("Not an SFWX file")
    version, n = struct.unpack("<HI", data[4:10])
    if version != VERSION:
        raise ValueError("SFWX version %d not supported" % version)
    header = json.loads(data[10:10 + n])
    body = data[10 + n:]
    times = len(header["hours"])
    out = {}
    for e in header["layers"]:
        g = e["grid"]
        raw = np.frombuffer(body[e["offset"]:e["offset"] + e["bytes"]], dtype="<i2")
        raw = raw.reshape(times, g["rows"], g["cols"])
        if e.get("encoding") == "delta":
            raw = undelta_rows(raw)
        vals = raw.astype(np.float64) * e["scale"]
        out[e["name"]] = np.where(raw == MISSING, np.nan, vals)
    return header, out
