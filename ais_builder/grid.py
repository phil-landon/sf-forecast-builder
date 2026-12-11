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
    """Takes 5-degree bands of hours per km2 per month, ranks every square
    against the whole source (``finish``) and keeps the files.

    Bands are kept as two bytes per square until then: the whole world
    at 0.01 degrees is about 1.3 GB."""

    header: dict
    box: tuple[float, float, float, float] | None = None
    tiles: dict[str, bytes] = field(default_factory=dict)
    world: np.ndarray = field(
        default_factory=lambda: np.zeros(
            (round(180 / WORLD_STEP), round(360 / WORLD_STEP)), dtype="u1"
        )
    )
    busiest: float = 0.0
    counts: np.ndarray = field(default_factory=lambda: np.zeros(sfais.LEVELS, dtype="i8"))
    bands: dict[int, np.ndarray] = field(default_factory=dict)
    table: np.ndarray | None = None

    def add_band(self, north: int, hours: np.ndarray) -> None:
        """``hours``: (500, 36000) from 180 W, row 0 at ``north``."""
        if hours.shape != (TILE_CELLS, BAND_COLS):
            raise ValueError(f"band must be {TILE_CELLS} x {BAND_COLS}")
        levels = sfais.encode(hours)
        if self.box:
            # Only the tiles being built count towards the ranking.
            keep = np.zeros(BAND_COLS, dtype=bool)
            for west in tile_wests(self.box):
                c0 = round((west + 180) / STEP)
                keep[c0 : c0 + TILE_CELLS] = True
            levels[:, ~keep] = 0
        self.counts += np.bincount(levels.ravel(), minlength=sfais.LEVELS)
        if levels.any():
            self.busiest = max(self.busiest, float(np.nanmax(np.where(levels > 0, hours, 0))))
            self.bands[north] = levels

    def finish(self) -> None:
        """Ranks every square and cuts the tiles and the world overview."""
        self.table = sfais.rank_table(self.counts)
        for north, levels in sorted(self.bands.items(), reverse=True):
            index = self.table[levels]
            # World overview: busiest fine square in each 0.2 degree square.
            r0 = round((90 - north) / WORLD_STEP)
            rows = TILE_CELLS // WORLD_BLOCK
            blocks = index.reshape(rows, WORLD_BLOCK, BAND_COLS // WORLD_BLOCK, WORLD_BLOCK)
            self.world[r0 : r0 + rows] = blocks.max(axis=(1, 3))
            for west in tile_wests(self.box):
                c0 = round((west + 180) / STEP)
                part = index[:, c0 : c0 + TILE_CELLS]
                if not part.any():
                    continue
                name = tile_name(north - TILE_DEG, west)
                self.tiles[name] = sfais.pack(
                    dict(self.header, kind="tile", north=north, west=west, step=STEP),
                    np.ascontiguousarray(part),
                )
        self.bands.clear()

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
        return float(sfais.decode(np.array([min(level, sfais.LEVELS - 1)]))[0])

    def index_for_hours(self, hours: float) -> int:
        """The index a square of ``hours`` gets."""
        if self.table is None:
            raise ValueError("finish() first")
        return int(self.table[sfais.encode(np.array([hours]))[0]])
