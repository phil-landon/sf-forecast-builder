"""The SFAIS file: one grid of ship traffic density, gzipped.

    bytes 0-3   "SFAI"
    bytes 4-5   version, little-endian uint16 (1)
    bytes 6-9   header length N, little-endian uint32
    bytes 10..  JSON header (N bytes, UTF-8)
    then        rows x cols bytes, one per square, row by row from the
                north-west corner (row 0 is the northern edge)

Each byte is a density level (see ``encode``): 0 is no traffic (or less
than 0.01 hours per square kilometre a month), and 1 to 255 is

    hours = 0.01 * 2 ** ((byte - 1) / 16)

hours of ships' time per square kilometre per month, so 255 is about
600 hours. One step is about 4.4 percent, much finer than the data's
own accuracy.
"""

from __future__ import annotations

import gzip
import json
import struct

import numpy as np

MAGIC = b"SFAI"
VERSION = 1
BASE_HOURS = 0.01
STEPS_PER_DOUBLING = 16


def encode(hours: np.ndarray) -> np.ndarray:
    """Hours per km2 per month -> one byte per square (NaN and <0.01 -> 0)."""
    h = np.nan_to_num(np.asarray(hours, dtype="f8"), nan=0.0)
    out = np.zeros(h.shape, dtype="u1")
    some = h >= BASE_HOURS
    if some.any():
        level = 1 + np.rint(STEPS_PER_DOUBLING * np.log2(h[some] / BASE_HOURS))
        out[some] = np.clip(level, 1, 255).astype("u1")
    return out


def decode(levels: np.ndarray) -> np.ndarray:
    """One byte per square -> hours per km2 per month (0 stays 0)."""
    b = np.asarray(levels, dtype="f8")
    return np.where(b > 0, BASE_HOURS * 2 ** ((b - 1) / STEPS_PER_DOUBLING), 0.0)


def pack(header: dict, levels: np.ndarray) -> bytes:
    """Writes a gzipped SFAIS file. ``header`` gets rows and cols added."""
    if levels.dtype != np.uint8 or levels.ndim != 2:
        raise ValueError("levels must be a 2-D uint8 grid")
    h = dict(header, rows=int(levels.shape[0]), cols=int(levels.shape[1]))
    for k in ("north", "west", "step"):
        if k not in h:
            raise ValueError(f"header needs {k}")
    text = json.dumps(h, separators=(",", ":"), sort_keys=True).encode()
    raw = MAGIC + struct.pack("<HI", VERSION, len(text)) + text + levels.tobytes()
    return gzip.compress(raw, compresslevel=9, mtime=0)


def unpack(data: bytes) -> tuple[dict, np.ndarray]:
    """Reads an SFAIS file (gzipped or not)."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    if data[:4] != MAGIC:
        raise ValueError("not an SFAIS file")
    version, n = struct.unpack_from("<HI", data, 4)
    if version != VERSION:
        raise ValueError(f"SFAIS version {version} not known")
    header = json.loads(data[10 : 10 + n])
    rows, cols = header["rows"], header["cols"]
    body = np.frombuffer(data, dtype="u1", count=rows * cols, offset=10 + n)
    return header, body.reshape(rows, cols)
