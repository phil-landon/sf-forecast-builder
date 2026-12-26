"""Cutting a worldwide density grid into tiles and one world overview.

The fine grid is each source's own: 0.01 degrees (about 1.1 km
north-south) for EMODnet, 0.005 degrees (about 550 m) for the World
Bank. It is read one 5-degree band of latitude at a time:

- tiles: 5 x 5 degree squares (500 x 500 squares at 0.01 degrees,
  1000 x 1000 at 0.005), only where there is
  some traffic, named by their south-west corner like the forecast band
  tiles (``n50w005`` is 50 to 55 N, 5 W to 0);
- world: the whole world at 0.2 degrees (1800 x 900 squares), each
  square the busiest fine square inside it, so lanes stay visible when a
  map is zoomed far out.

A source can ask for its squares to be cleaned first (``median``): each
square takes the middle value of the 5 x 5 squares round it. The World
Bank map's open ocean is speckled with lone squares (and 2 x 2 groups,
where one of its squares fell across four of ours) of very high counts
among empty ones; ranked as they were, they made most of the Pacific,
Indian Ocean and South Atlantic "medium" or "high" in latitude bands,
because the world overview keeps the busiest square of every 40 x 40
(seen on a phone, 2026-12-11). The middle value drops lone squares and
keeps lanes, which are many squares long.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import sfais

STEP = 0.01  # the usual fine grid; a source can have its own
TILE_DEG = 5
TILE_CELLS = round(TILE_DEG / STEP)  # 500
WORLD_STEP = 0.2
WORLD_BLOCK = round(WORLD_STEP / STEP)  # 20
BAND_COLS = round(360 / STEP)  # 36000


def median_filter(levels: np.ndarray, above: np.ndarray | None = None,
                  below: np.ndarray | None = None, size: int = 5,
                  chunk: int = 4096) -> np.ndarray:
    """Each square's middle value among the ``size`` x ``size`` squares
    round it. ``above`` and ``below`` are the bands to the north and south
    (None: nothing there); east and west wrap round the world. Done a
    ``chunk`` of columns at a time to keep memory down (25 copies of a
    whole band would be 3.6 GB at 0.005 degrees)."""
    r = size // 2
    rows, cols = levels.shape
    blank = np.zeros((r, cols), levels.dtype)
    ext = np.vstack([
        blank if above is None else above[-r:],
        levels,
        blank if below is None else below[:r],
    ])
    ext = np.concatenate([ext[:, -r:], ext, ext[:, :r]], axis=1)
    out = np.empty_like(levels)
    middle = size * size // 2
    for c0 in range(0, cols, chunk):
        c1 = min(cols, c0 + chunk)
        width = c1 - c0
        win = ext[:, c0 : c1 + 2 * r]
        stack = np.stack([win[a : a + rows, b : b + width]
                          for a in range(size) for b in range(size)])
        out[:, c0:c1] = np.partition(stack, middle, axis=0)[middle]
    return out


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
    is about 1.3 GB at 0.01 degrees and 5 GB at 0.005."""

    header: dict
    box: tuple[float, float, float, float] | None = None
    step: float = STEP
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
    median: bool = False  # clean lone squares first (see median_filter)
    by_hours: bool = False  # index by hours, not by rank (sfais.hours_table)

    @property
    def cells(self) -> int:
        """Squares along a tile's side."""
        return round(TILE_DEG / self.step)

    @property
    def cols(self) -> int:
        """Squares round the world."""
        return round(360 / self.step)

    def add_band(self, north: int, hours: np.ndarray) -> None:
        """``hours``: (cells, cols) from 180 W, row 0 at ``north`` (500 x
        36000 at 0.01 degrees)."""
        if hours.shape != (self.cells, self.cols):
            raise ValueError(f"band must be {self.cells} x {self.cols}")
        levels = sfais.encode(hours)
        if self.box:
            # Only the tiles being built count towards the ranking.
            keep = np.zeros(self.cols, dtype=bool)
            for west in tile_wests(self.box):
                c0 = round((west + 180) / self.step)
                keep[c0 : c0 + self.cells] = True
            levels[:, ~keep] = 0
        if not self.median:
            # With the median filter the squares are counted once cleaned.
            self.counts += np.bincount(levels.ravel(), minlength=sfais.LEVELS)
        if levels.any():
            self.busiest = max(self.busiest, float(np.nanmax(np.where(levels > 0, hours, 0))))
            self.bands[north] = levels

    def finish(self) -> None:
        """Gives every square its index and cuts the tiles and the world
        overview."""
        if self.median:
            self._clean()
        self.table = sfais.hours_table() if self.by_hours else sfais.rank_table(self.counts)
        for north, levels in sorted(self.bands.items(), reverse=True):
            index = self.table[levels]
            # World overview: busiest fine square in each 0.2 degree square.
            r0 = round((90 - north) / WORLD_STEP)
            block = round(WORLD_STEP / self.step)
            rows = self.cells // block
            blocks = index.reshape(rows, block, self.cols // block, block)
            self.world[r0 : r0 + rows] = blocks.max(axis=(1, 3))
            for west in tile_wests(self.box):
                c0 = round((west + 180) / self.step)
                part = index[:, c0 : c0 + self.cells]
                if not part.any():
                    continue
                name = tile_name(north - TILE_DEG, west)
                self.tiles[name] = sfais.pack(
                    dict(self.header, kind="tile", north=north, west=west, step=self.step),
                    np.ascontiguousarray(part),
                )
        self.bands.clear()

    def _clean(self) -> None:
        """Runs median_filter over every band, north first, with the
        bands either side (as they were) for the rows at its edges, and
        counts the cleaned squares for the ranking."""
        norths = sorted(self.bands, reverse=True)
        above = None  # the band to the north, before cleaning
        for i, north in enumerate(norths):
            levels = self.bands[north]
            south = norths[i + 1] if i + 1 < len(norths) else None
            below = self.bands[south] if south == north - TILE_DEG else None
            near = above if above is not None and above[0] == north + TILE_DEG else None
            clean = median_filter(levels, None if near is None else near[1], below)
            above = (north, levels)
            if clean.any():
                self.bands[north] = clean
                self.counts += np.bincount(clean.ravel(), minlength=sfais.LEVELS)
            else:
                del self.bands[north]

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
