"""The SFAIS file: one grid of ship traffic density, gzipped.

    bytes 0-3   "SFAI"
    bytes 4-5   version, little-endian uint16 (1)
    bytes 6-9   header length N, little-endian uint32
    bytes 10..  JSON header (N bytes, UTF-8)
    then        rows x cols bytes, one per square, row by row from the
                north-west corner (row 0 is the northern edge)
    then        a seal when the build has a key (forecast_builder/seal.py,
                docs/FORMAT.md); readers skip it

Each byte is a traffic index from 0 to 100: 0 is no traffic, and 1 to
100 is the square's rank among all the source's squares with traffic
(a percentile: 80 means busier than 80 percent of them). Each source is
ranked on its own, so sources that measure in different units (hours,
counts of positions) come out on the same scale.

Leisure boats are the exception (``hours_table``): most of their squares
are open sea crossed by a boat or two, so ranked, nearly every coast came
out at 98 to 100 and looked the same (seen on charts, December 2026).
Their index is a log scale of the hours instead:

    index = 1 + log10(hours / 0.01) / 0.06, from 1 to 100

(one step is about 15 percent; 50 is 8.7 hours, 100 is 8,700 and up).
index.json's "units" says which a site has.

On the way, densities are kept as a 16-bit log scale (``encode``): 0
for less than 0.001 hours per square kilometre a month, then

    hours = 0.001 * 2 ** ((level - 1) / 64)

(one step is about 1.1 percent, and the scale never runs out: World
Bank counts reach millions), which is what the ranking is worked out
from.
"""

from __future__ import annotations

import gzip
import json
import struct

import numpy as np

from forecast_builder import seal

MAGIC = b"SFAI"
VERSION = 1
BASE_HOURS = 0.001
STEPS_PER_DOUBLING = 64
LEVELS = 65536
HOURS_AT_1 = 0.01  # the leisure boats' scale (hours_table)
HOURS_STEP = 0.06  # powers of ten to a step


def encode(hours: np.ndarray) -> np.ndarray:
    """Hours per km2 per month -> a 16-bit log level (NaN and <0.001 -> 0)."""
    h = np.nan_to_num(np.asarray(hours, dtype="f8"), nan=0.0)
    out = np.zeros(h.shape, dtype="u2")
    some = h >= BASE_HOURS
    if some.any():
        with np.errstate(over="ignore"):
            level = 1 + np.rint(STEPS_PER_DOUBLING * np.log2(h[some] / BASE_HOURS))
        out[some] = np.clip(level, 1, LEVELS - 1).astype("u2")
    return out


def decode(levels: np.ndarray) -> np.ndarray:
    """A 16-bit log level -> hours per km2 per month (0 stays 0)."""
    b = np.asarray(levels, dtype="f8")
    return np.where(b > 0, BASE_HOURS * 2 ** ((b - 1) / STEPS_PER_DOUBLING), 0.0)


def rank_table(counts: np.ndarray) -> np.ndarray:
    """From how many squares have each log level (``LEVELS`` counts), the
    index (0-100) for each level: its percentile among squares with
    traffic."""
    out = np.zeros(len(counts), dtype="u1")
    some = counts[1:].astype("f8")
    total = some.sum()
    if total == 0:
        return out
    cdf = np.cumsum(some) / total
    out[1:] = np.clip(np.ceil(100 * cdf), 1, 100).astype("u1")
    return out


def hours_table() -> np.ndarray:
    """The index (0-100) for each log level on the leisure boats' scale:
    by hours, not by rank (see the top of this file)."""
    out = np.zeros(LEVELS, dtype="u1")
    # In logs, as the highest levels are too big a number of hours to hold.
    log_hours = np.log10(BASE_HOURS) + np.arange(LEVELS - 1) / STEPS_PER_DOUBLING * np.log10(2)
    index = 1 + np.rint((log_hours - np.log10(HOURS_AT_1)) / HOURS_STEP)
    out[1:] = np.clip(index, 1, 100).astype("u1")
    return out


def hours_at(index: int) -> float:
    """The hours ``index`` stands for on that scale."""
    return HOURS_AT_1 * 10 ** (HOURS_STEP * (index - 1))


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
    return gzip.compress(seal.seal(raw, seal.env_key()), compresslevel=9, mtime=0)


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
