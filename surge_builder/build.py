"""Makes the one file: squares of a quarter of a degree along the world's
coasts, and what the weather does to the height of the sea in each, every two
hours. See docs/SURGE.md for the layout.

Only squares where it matters at some time are in the file (KEEP_LOWER,
KEEP_HIGHER), so one that isn't there means the sea keeps close to its tide.
Along most coasts, most days, that is so, which keeps the file small.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import noaa

MAGIC = b"SFSURGE1"
ROWS, COLS = 720, 1440  # quarter degrees, from 90 S and 180 W
STEP_HOURS = 2
UNIT_METRES = 0.05
NO_FIGURE = -128
# From how much lower or higher than the tide a square is worth keeping. Less
# water matters sooner to a boat than more.
KEEP_LOWER, KEEP_HIGHER = 0.25, 0.45
_COAST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "forecast_builder", "coast_squares.txt")


def coast_mask() -> np.ndarray:
    """The quarter-degree squares inside the 1 degree coast squares."""
    mask = np.zeros((ROWS, COLS), bool)
    for ns, lat, ew, lon in re.findall(r"^([ns])(\d+)([ew])(\d+)$", open(_COAST).read(), re.M):
        r = (int(lat) * (1 if ns == "n" else -1) + 90) * 4
        c = (int(lon) * (1 if ew == "e" else -1) + 180) * 4
        mask[r:r + 4, c:c + 4] = True
    return mask


def square_of(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    row = np.clip(np.floor((lat + 90) * 4).astype(int), 0, ROWS - 1)
    return row * COLS + np.floor((lon + 180) * 4).astype(int) % COLS


def averages(values: np.ndarray, square: np.ndarray) -> np.ndarray:
    """The average of each square's points that are wet; NaN with none."""
    wet = np.isfinite(values)
    n = np.bincount(square[wet], minlength=ROWS * COLS)
    total = np.bincount(square[wet], values[wet], minlength=ROWS * COLS)
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, total / np.maximum(n, 1), np.nan)


def fill_from_neighbours(grid: np.ndarray, empty: np.ndarray) -> np.ndarray:
    """[grid] (times x squares), with each square in [empty] given the average
    of the squares that touch it: a harbour just inland of the model's sea."""
    g = grid.reshape(-1, ROWS, COLS)
    total, n = np.zeros_like(g), np.zeros_like(g)
    have = np.isfinite(g)
    v = np.where(have, g, 0)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            a, b = slice(max(0, dr), ROWS + min(0, dr)), slice(max(0, -dr), ROWS + min(0, -dr))
            total[:, a] += np.roll(v, dc, 2)[:, b]
            n[:, a] += np.roll(have, dc, 2)[:, b]
    near = np.where(n > 0, total / np.maximum(n, 1), np.nan).reshape(grid.shape)
    return np.where(empty, near, grid)


def pack(run, hours: list[int], grid: np.ndarray) -> bytes:
    """The file for [grid]: hours x squares, in metres, NaN outside."""
    with np.errstate(invalid="ignore"):
        keep = np.flatnonzero(((grid <= -KEEP_LOWER) | (grid >= KEEP_HIGHER)).any(0))
    v = grid[:, keep].T
    small = np.where(np.isfinite(v), np.clip(np.round(np.nan_to_num(v) / UNIT_METRES), -127, 127), NO_FIGURE)
    head = json.dumps({"run": run.strftime("%Y-%m-%dT%H:%M:%SZ"), "hours": hours, "unit": UNIT_METRES,
                       "rows": ROWS, "cols": COLS, "squares": len(keep), "credit": noaa.CREDIT}).encode()
    raw = MAGIC + struct.pack("<I", len(head)) + head + keep.astype("<u4").tobytes() + small.astype("i1").tobytes()
    return gzip.compress(raw, 9, mtime=0)


def build(source, step: int = STEP_HOURS, last: int | None = None, workers: int = 4) -> bytes:
    hours = list(range(0, min(source.last_hour(), last or 10 ** 6) + 1, step))
    square = square_of(*source.places())
    coast = coast_mask().ravel()
    # Left as they are read, so only one hour's points are held for each worker.
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda h: averages(source.surge(h), square).astype("f4"), hours))
    grid = np.stack(rows)
    has_points = np.bincount(square, minlength=ROWS * COLS) > 0
    grid = fill_from_neighbours(grid, coast & ~has_points)
    grid[:, ~coast] = np.nan
    if np.isfinite(grid).any(0).sum() < 0.5 * (coast & has_points).sum():
        raise RuntimeError("too few squares have figures")
    return pack(source.run, hours, grid)
