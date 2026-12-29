"""Ten years of recorded waves (docs/HISTORY.md, "Wave files"), on a site
of their own beside the winds:

- `map/<MM>.sfwx.gz`: the whole world at 1 degree, one value per point for
  the month over all the years: how high the waves are and where they come
  from.
- `waves/<MM>/<tile>.sfwx.gz`: every 6-hourly sea of the month at 0.75
  degrees, each year apart, in the fine winds' tiles.
- `map/year.sfwx.gz` (with the index): each month's middle wave height.
"""

import datetime as dt
import gzip
import json
import os

import numpy as np

from forecast_builder import grid
from forecast_builder.sfwx import MISSING, unpack

from . import build, fine

EVERY_HOURS = 6
DEGREES, STRIDE, TILE, POINTS = fine.DEGREES, fine.STRIDE, fine.TILE, fine.POINTS
# (layer, units, step) of each tile, in the order the source gives them.
LAYERS = (("wave_height", "m", 0.1), ("wave_period", "s", 1.0), ("wave_from", "deg", 15.0))
# The map files say how often waves were at least this high, in metres.
OVER = (0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6)
# Heights are counted in steps of 0.1 m, and none is near 25 m.
BIN, BINS = 0.1, 250
NOTES = ["Recorded waves from past years, not a forecast.",
         "ERA5 is a weather model's record; its waves are on a grid of about 40 km. It tends "
         "to read low in storms and near coasts, and has none in small sheltered waters."]


def month_times(year, month):
    """The month's 6-hourly times and the first of the next month."""
    return fine.month_times(year, month)[::EVERY_HOURS // fine.EVERY_HOURS]


def over_name(metres):
    """over_2_5 for 2.5 m, over_4 for 4 m."""
    return "over_" + ("%g" % metres).replace(".", "_")


class Tally:
    """Adds up a month's seas a few at a time, as all of them at once would
    not fit in memory."""

    def __init__(self, shape):
        self.high = np.zeros((BINS,) + shape, "i4")
        self.over = np.zeros((len(OVER),) + shape, "i4")
        self.count = np.zeros((8,) + shape, "i4")
        self.metres = np.zeros((8,) + shape)
        self.period = np.zeros(shape)
        self.times = 0

    def add(self, height, period, come_from):
        """One time: [rows][cols] each, NaN on land and ice."""
        self.times += 1
        r, c = np.nonzero(np.isfinite(height) & np.isfinite(period) & np.isfinite(come_from))
        h = height[r, c]
        point = np.floor((come_from[r, c] + 22.5) / 45).astype(int) % 8
        self.high[np.clip(np.round(h / BIN).astype(int), 0, BINS - 1), r, c] += 1
        for k, metres in enumerate(OVER):
            self.over[k, r, c] += h >= metres
        self.count[point, r, c] += 1
        self.metres[point, r, c] += h
        self.period[r, c] += period[r, c]

    def statistics(self):
        """{layer: (units, scale, [rows][cols])}. A point with ice, or no
        record, more than half the time has no data."""
        n = self.high.sum(0)
        known = n * 2 > self.times
        n = np.where(known, n, 1)
        reached = np.cumsum(self.high, axis=0)

        def only(values):
            return np.where(known, values, np.nan)

        def middle(part):
            return only((reached >= part * n).argmax(0) * BIN)

        out = {"height_mean": ("m", 0.1, only(self.metres.sum(0) / n)),
               "height_p10": ("m", 0.1, middle(0.1)), "height_p50": ("m", 0.1, middle(0.5)),
               "height_p90": ("m", 0.1, middle(0.9)),
               "period_mean": ("s", 0.5, only(self.period / n))}
        for k, metres in enumerate(OVER):
            out[over_name(metres)] = ("%", 1, only(100 * self.over[k] / n))
        for k, name in enumerate(build.DIRECTIONS):
            here = self.count[k]
            out["share_" + name] = ("%", 1, only(100 * here / n))
            out["height_" + name] = ("m", 0.2, np.where(known & (here > 0), self.metres[k]
                                                        / np.maximum(here, 1), np.nan))
        return out


def _header(kind, area, years, hours, **more):
    return dict(build._header(kind, area, years, hours, **more), notes=NOTES)


def map_file(month, years, tally):
    layers = [(name, units, scale, build._world_grid(build.MAP_DEGREES), grid.quantise(v, scale)[None])
              for name, (units, scale, v) in tally.statistics().items()]
    return build._gz(_header("wave-map", build.WORLD, years, [0], month=month), layers)


def wave_tile(month, corner, years, seas):
    """[seas] is one [3][times][rows][cols] world array of whole steps per
    year. None where no year has waves."""
    south, west = corner
    r, c = int((south + 90) / DEGREES), int((west + 180) / DEGREES)
    cuts = [s[:, :, r:r + POINTS + 1, c:c + POINTS + 1] for s in seas]
    if all((cut[0] == MISSING).all() for cut in cuts):
        return None
    g = {"lat0": float(south), "lon0": float(west), "dlat": DEGREES, "dlon": DEGREES,
         "rows": POINTS + 1, "cols": POINTS + 1}
    layers = [("%s_%d" % (name, year), units, scale, g, cut[k])
              for year, cut in zip(years, cuts) for k, (name, units, scale) in enumerate(LAYERS)]
    name = fine.tile_name(south, west)
    area = {"key": name, "name": name, "south": south, "north": south + TILE,
            "west": west, "east": west + TILE}
    hours = [EVERY_HOURS * k for k in range(seas[0].shape[1])]
    return build._gz(_header("waves", area, years, hours, month=month, start="%02d-01" % month), layers)


def build_month(out_dir, source, month, years=None, only_tiles=None, log=print):
    """Every file of one month. Returns {kind: [bytes of each file]}."""
    last = source.last_time()
    years = years or build.whole_years(last)
    held = build.years_for(month, years, last)
    corners = fine.tiles(source.land(STRIDE) < 0.5)
    if only_tiles:
        corners = [t for t in corners if fine.tile_name(*t) in only_tiles]
    size = build._world_grid(build.MAP_DEGREES)
    tally, seas = Tally((size["rows"], size["cols"])), []
    for year in held:
        times, parts = month_times(year, month), []
        # A few days at a time: the whole month at once is a lot of memory.
        for i in range(0, len(times), 40):
            tiled, mapped = source.waves(times[i:i + 40], (STRIDE, build.MAP_STRIDE))
            parts.append(np.stack([grid.quantise(tiled[k], scale) for k, (_, _, scale) in enumerate(LAYERS)]))
            if year in years:
                # The last time belongs to the next month.
                for k in range(min(mapped.shape[1], len(times) - 1 - i)):
                    tally.add(*mapped[:, k])
        seas.append(np.concatenate(parts, axis=1))
        log("%d-%02d read (%d times)" % (year, month, len(times)))
    sizes = {"map": [build._write(os.path.join(out_dir, "map", "%02d.sfwx.gz" % month),
                                  map_file(month, years, tally))], "waves": []}
    for corner in corners:
        data = wave_tile(month, corner, held, seas)
        if data:
            path = os.path.join(out_dir, "waves", "%02d" % month, fine.tile_name(*corner) + ".sfwx.gz")
            sizes["waves"].append(build._write(path, data))
    log("month %02d: map %d KB, %d wave files, average %d KB, %d MB in all" % (
        month, sizes["map"][0] // 1024, len(sizes["waves"]),
        sum(sizes["waves"]) / max(1, len(sizes["waves"])) // 1024, sum(sizes["waves"]) // 1024 ** 2))
    return sizes


def finish(out_dir, created=None):
    """The year file and the index, from the months already in [out_dir].
    Raises if a month is missing or was built for other years. Ice closes
    some waters for a month, so the months need not have the same tiles:
    [tiles] are those that every month has, and [some] the rest by month."""
    created = created or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    middle, years, parts, found = [], None, {}, {}
    for month in range(1, 13):
        part = "%02d" % month
        with open(os.path.join(out_dir, "map", part + ".sfwx.gz"), "rb") as f:
            head, layers = unpack(gzip.decompress(f.read()))
        if years not in (None, head["years"]):
            raise ValueError("month %s has years %s, not %s" % (part, head["years"], years))
        years = head["years"]
        middle.append(layers["height_p50"][0])
        names = sorted(os.listdir(os.path.join(out_dir, "waves", part)))
        with open(os.path.join(out_dir, "waves", part, names[0]), "rb") as f:
            tile, _ = unpack(gzip.decompress(f.read()))
        if tile["years"][:len(years)] != years:
            raise ValueError("month %s has tiles of %s, not %s" % (part, tile["years"], years))
        parts[part] = {"start": tile["start"], "years": tile["years"]}
        found[part] = {n[:-len(".sfwx.gz")] for n in names}
    always = set.intersection(*found.values())
    cube = np.stack([grid.quantise(m, 0.1) for m in middle])
    build._write(os.path.join(out_dir, "map", "year.sfwx.gz"),
                 build._gz(_header("wave-year", build.WORLD, years, list(range(12))),
                           [("height_p50", "m", 0.1, build._world_grid(build.MAP_DEGREES), cube)]))
    index = {"provider": "era5-waves", "model": "ERA5", "format": build.FORMAT, "created": created,
             "years": years, "credits": build.CREDITS, "notes": NOTES, "mapDegrees": build.MAP_DEGREES,
             "waveDegrees": DEGREES, "tileDegrees": TILE, "everyHours": EVERY_HOURS, "parts": parts,
             "tiles": sorted(always), "some": {p: sorted(t - always) for p, t in found.items() if t - always}}
    build._write(os.path.join(out_dir, "index.json"), json.dumps(index, separators=(",", ":")).encode())
    return index
