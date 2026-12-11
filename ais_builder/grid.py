"""Cutting a worldwide density grid into tiles and one world overview.

The fine grid is 0.01 degrees (about 1.1 km north-south). It is built
one 5-degree band of latitude at a time, so memory stays small:

- tiles: 5 x 5 degree squares (500 x 500 squares), only where there is
  some traffic, named by their south-west corner like the forecast band
  tiles (``n50w005`` is 50 to 55 N, 5 W to 0);
- world: the whole world at 0.2 degrees (1800 x 900 squares), each
  square the busiest fine square inside it, so lanes stay visible when a
  map is zoomed far out.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import sfais

STEP = 0.01
TILE_DEG = 5
TILE_CELLS = round(TILE_DEG / STEP)  # 500
WORLD_STEP = 0.2
WORLD_BLOCK = round(WORLD_STEP / STEP)  # 20
BAND_COLS = round(360 / STEP)  # 36000


def tile_name(south: int, west: int) -> str:
    ns = "n" if south >= 0 else "s"
    ew = "e" if west >= 0 else "w"
    return f"{ns}{abs(south):02d}{ew}{abs(west):03d}"


def band_norths(box: tuple[float, float, float, float] | None = None) -> list[int]:
    """North edges of the 5-degree bands to build, north first.

    ``box`` (south, west, north, east) limits them to bands it touches."""
    out = []
    for north in range(90, -90, -TILE_DEG):
        south = north - TILE_DEG
        if box and (north <= box[0] or south >= box[2]):
            continue
        out.append(north)
    return out


def tile_wests(box: tuple[float, float, float, float] | None = None) -> list[int]:
    out = []
    for west in range(-180, 180, TILE_DEG):
        if box and (west + TILE_DEG <= box[1] or west >= box[3]):
            continue
        out.append(west)
    return out


@dataclass
class Cutter:
    """Takes 5-degree bands of hours per km2 per month and keeps the files."""

    header: dict
    box: tuple[float, float, float, float] | None = None
    tiles: dict[str, bytes] = field(default_factory=dict)
    world: np.ndarray = field(
        default_factory=lambda: np.zeros(
            (round(180 / WORLD_STEP), round(360 / WORLD_STEP)), dtype="u1"
        )
    )
    busiest: float = 0.0
    counts: np.ndarray = field(default_factory=lambda: np.zeros(256, dtype="i8"))

    def add_band(self, north: int, hours: np.ndarray) -> None:
        """``hours``: (500, 36000) from 180 W, row 0 at ``north``."""
        if hours.shape != (TILE_CELLS, BAND_COLS):
            raise ValueError(f"band must be {TILE_CELLS} x {BAND_COLS}")
        levels = sfais.encode(hours)
        self.counts += np.bincount(levels.ravel(), minlength=256)
        if levels.any():
            self.busiest = max(self.busiest, float(np.nanmax(hours)))
        # World overview: busiest fine square in each 0.2 degree square.
        r0 = round((90 - north) / WORLD_STEP)
        rows = TILE_CELLS // WORLD_BLOCK
        blocks = levels.reshape(rows, WORLD_BLOCK, BAND_COLS // WORLD_BLOCK, WORLD_BLOCK)
        self.world[r0 : r0 + rows] = np.maximum(
            self.world[r0 : r0 + rows], blocks.max(axis=(1, 3))
        )
        for west in tile_wests(self.box):
            c0 = round((west + 180) / STEP)
            part = levels[:, c0 : c0 + TILE_CELLS]
            if not part.any():
                continue
            name = tile_name(north - TILE_DEG, west)
            self.tiles[name] = sfais.pack(
                dict(self.header, kind="tile", north=north, west=west, step=STEP),
                np.ascontiguousarray(part),
            )

    def world_file(self) -> bytes:
        return sfais.pack(
            dict(self.header, kind="world", north=90, west=-180, step=WORLD_STEP),
            self.world,
        )

    def percentile(self, q: float) -> float:
        """Hours at the ``q`` percentile (0-100) of squares with traffic."""
        some = self.counts[1:]
        total = some.sum()
        if total == 0:
            return 0.0
        level = 1 + int(np.searchsorted(np.cumsum(some), total * q / 100))
        return float(sfais.decode(np.array([min(level, 255)]))[0])

    def share_at_least(self, hours: float) -> float:
        """Share of squares with some traffic that have at least ``hours``."""
        some = self.counts[1:].sum()
        if some == 0:
            return 0.0
        level = int(sfais.encode(np.array([hours]))[0])
        return float(self.counts[max(level, 1) :].sum() / some)
