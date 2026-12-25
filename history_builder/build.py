"""Builds one month's files, and the index once every month is there.

- `map/<MM>.sfwx.gz`: the whole world at 1 degree, one value per point for
  the month over all the years: how strong the wind is and where it comes
  from (docs/HISTORY.md).
- `winds/<MM>-<half>/<tile>.sfwx.gz`: 15 x 15 degree tiles at 1.5 degrees
  with every 6-hourly wind of that half month, each year apart, so a
  passage can be sailed on what really blew in each year.
- `map/year.sfwx.gz` (with the index): each month's middle wind speed.
"""

import calendar
import datetime as dt
import gzip
import json
import os

import numpy as np

from forecast_builder import grid, seal
from forecast_builder.sfwx import MISSING, pack, unpack

from .era5 import EVERY_HOURS

FORMAT = 1
YEARS = 10
MAP_DEGREES, MAP_STRIDE = 1, 4
WIND_DEGREES, WIND_STRIDE = 1.5, 6
TILE = 15
HALVES = {1: (1, 16), 2: (16, None)}
DIRECTIONS = ("n", "ne", "e", "se", "s", "sw", "w", "nw")
CALM = 1.5  # m/s, about 3 knots: too little to have a direction
STRONG, GALE = 10.8, 17.2  # m/s: the start of force 6 and of force 8
# A passage that begins in one year ends in the next, so the first months
# also hold the year after the last whole one, when it is there.
NEXT_YEAR_MONTHS = (1, 2, 3)
CREDITS = [
    "Contains modified Copernicus Climate Change Service information "
    "(ERA5 hourly data on single levels, CC BY 4.0). Neither the European Commission nor "
    "ECMWF is responsible for any use that may be made of it."]
NOTES = ["Recorded wind from past years, not a forecast.",
         "ERA5 is a weather model's record on a grid of about 31 km. It tends to read low "
         "in gales and near coasts and mountains."]


def whole_years(last_time):
    """The [YEARS] latest whole years that end by [last_time]."""
    last = last_time.year if last_time >= dt.datetime(last_time.year, 12, 31, 18) else last_time.year - 1
    return list(range(last - YEARS + 1, last + 1))


def years_for(month, years, last_time):
    """The years a month's wind tiles hold."""
    nxt = years[-1] + 1
    if month in NEXT_YEAR_MONTHS and last_time >= dt.datetime(nxt, month + 1, 1):
        return years + [nxt]
    return list(years)


def half_times(year, month, half):
    """The 6-hourly times of half a month and the first one after it, so
    that two parts meet. 29 February is left out: most years have none."""
    first, end = HALVES[half]
    start = dt.datetime(year, month, first)
    if end:
        stop = dt.datetime(year, month, end)
        n = (stop - start).days * 24 // EVERY_HOURS
    else:
        days = 28 if month == 2 else calendar.monthrange(year, month)[1]
        n = (days - first + 1) * 24 // EVERY_HOURS
        stop = dt.datetime(year + month // 12, month % 12 + 1, 1)
    return [start + dt.timedelta(hours=EVERY_HOURS * k) for k in range(n)] + [stop]


def direction_of(u, v):
    """Which of the 8 DIRECTIONS the wind comes from."""
    deg = np.degrees(np.arctan2(-u, -v)) % 360
    return (np.floor((deg + 22.5) / 45).astype("i1")) % 8


def near_sea(land):
    """Points of sea, and land points next to one, so that a reader can
    blend right up to the shore."""
    sea = land < 0.5
    out = sea.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            s = np.roll(sea, dx, axis=1)
            if dy == 1:
                out[1:] |= s[:-1]
            elif dy == -1:
                out[:-1] |= s[1:]
            else:
                out |= s
    return out


def statistics(u, v):
    """{layer: (units, scale, [rows][cols])} for [times][rows][cols] winds."""
    speed = np.hypot(u, v)
    calm = speed < CALM
    towards = direction_of(u, v)
    p10, p50, p90 = np.percentile(speed, (10, 50, 90), axis=0)
    out = {"speed_mean": ("m/s", 0.1, speed.mean(0)),
           "speed_p10": ("m/s", 0.1, p10), "speed_p50": ("m/s", 0.1, p50),
           "speed_p90": ("m/s", 0.1, p90),
           "strong": ("%", 0.1, 100 * (speed >= STRONG).mean(0)),
           "gale": ("%", 0.1, 100 * (speed >= GALE).mean(0)),
           "calm": ("%", 1, 100 * calm.mean(0))}
    for k, name in enumerate(DIRECTIONS):
        here = (towards == k) & ~calm
        n = here.sum(0)
        out["share_" + name] = ("%", 1, 100 * here.mean(0))
        with np.errstate(invalid="ignore", divide="ignore"):
            out["speed_" + name] = ("m/s", 0.2, np.where(n > 0, (speed * here).sum(0) / n, np.nan))
    return out


def _gz(header, layers):
    return gzip.compress(seal.seal(pack(header, layers), seal.env_key()), 9, mtime=0)


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def _header(kind, area, years, hours, **more):
    return dict({"provider": "era5-" + kind, "model": "ERA5", "format": FORMAT, "kind": kind,
                 "area": area, "years": years, "hours": hours, "credits": CREDITS,
                 "notes": NOTES}, **more)


WORLD = {"key": "world", "name": "World", "south": -90, "north": 90, "west": -180, "east": 180}


def _world_grid(degrees):
    return {"lat0": -90.0, "lon0": -180.0, "dlat": degrees, "dlon": degrees,
            "rows": int(180 / degrees) + 1, "cols": int(360 / degrees) + 1}


def map_file(month, years, u, v, keep):
    layers = []
    for name, (units, scale, values) in statistics(u, v).items():
        q = grid.quantise(np.where(keep, values, np.nan), scale)
        layers.append((name, units, scale, _world_grid(MAP_DEGREES), q[None]))
    return _gz(_header("map", WORLD, years, [0], month=month), layers)


def tiles(keep):
    """South-west corners of the tiles with any sea."""
    n = int(TILE / WIND_DEGREES)
    return [(s, w) for s in range(-90, 90, TILE) for w in range(-180, 180, TILE)
            if keep[int((s + 90) / WIND_DEGREES):][:n + 1,
               int((w + 180) / WIND_DEGREES):][:, :n + 1].any()]


def wind_tile(month, half, corner, years, winds):
    """[winds] is one [2][times][rows][cols] world array per year."""
    (s, w), n = corner, int(TILE / WIND_DEGREES)
    r, c = int((s + 90) / WIND_DEGREES), int((w + 180) / WIND_DEGREES)
    g = {"lat0": float(s), "lon0": float(w), "dlat": WIND_DEGREES, "dlon": WIND_DEGREES,
         "rows": n + 1, "cols": n + 1}
    layers = []
    for year, wind in zip(years, winds):
        for k, name in enumerate(("wind_u", "wind_v")):
            cut = wind[k][:, r:r + n + 1, c:c + n + 1]
            layers.append(("%s_%d" % (name, year), "m/s", 0.5, g, grid.quantise(cut, 0.5)))
    name = grid.square_name(s, w)
    area = {"key": name, "name": "%s to %s" % (name, grid.square_name(s + TILE, w + TILE)),
            "south": s, "north": s + TILE, "west": w, "east": w + TILE}
    hours = [EVERY_HOURS * k for k in range(winds[0].shape[1])]
    return _gz(_header("winds", area, years, hours, month=month, half=half,
                       start="%02d-%02d" % (month, HALVES[half][0])), layers)


def build_month(out_dir, source, month, years=None, only_tiles=None, log=print):
    """Every file for one month. Returns {kind: [bytes of each file]}."""
    last = source.last_time()
    years = years or whole_years(last)
    tile_years = years_for(month, years, last)
    keep_map = near_sea(source.land(MAP_STRIDE))
    keep_tiles = tiles(source.land(WIND_STRIDE) < 0.5)
    if only_tiles:
        keep_tiles = [t for t in keep_tiles if grid.square_name(*t) in only_tiles]
    sizes = {"map": [], "winds": []}
    halves, stats = {1: [], 2: []}, []
    for year in tile_years:
        a, b = half_times(year, month, 1), half_times(year, month, 2)
        # The first half ends with the second half's first time.
        times = a[:-1] + b
        coarse, fine = source.winds(times, (WIND_STRIDE, MAP_STRIDE))
        halves[1].append(coarse[:, :len(a)])
        halves[2].append(coarse[:, len(a) - 1:])
        if year in years:
            stats.append(fine[:, :-1])
        log("%d-%02d read (%d times)" % (year, month, len(times)))
    wind = np.concatenate(stats, axis=1)
    sizes["map"].append(_write(os.path.join(out_dir, "map", "%02d.sfwx.gz" % month),
                               map_file(month, years, wind[0], wind[1], keep_map)))
    for half, winds in halves.items():
        for corner in keep_tiles:
            path = os.path.join(out_dir, "winds", "%02d-%d" % (month, half),
                                grid.square_name(*corner) + ".sfwx.gz")
            sizes["winds"].append(_write(path, wind_tile(month, half, corner, tile_years, winds)))
    log("month %02d: map %d KB, %d wind files, average %d KB" % (
        month, sizes["map"][0] // 1024, len(sizes["winds"]),
        sum(sizes["winds"]) / max(1, len(sizes["winds"])) // 1024))
    return sizes


def finish(out_dir, created=None):
    """The year file and the index, from the months already in [out_dir].
    Raises if a month is missing or was built for other years."""
    created = created or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    middle, years, parts = [], None, {}
    for month in range(1, 13):
        path = os.path.join(out_dir, "map", "%02d.sfwx.gz" % month)
        with open(path, "rb") as f:
            head, layers = unpack(gzip.decompress(f.read()))
        if years not in (None, head["years"]):
            raise ValueError("month %02d has years %s, not %s" % (month, head["years"], years))
        years = head["years"]
        middle.append(layers["speed_p50"][0])
        for half in HALVES:
            part = "%02d-%d" % (month, half)
            names = sorted(os.listdir(os.path.join(out_dir, "winds", part)))
            with open(os.path.join(out_dir, "winds", part, names[0]), "rb") as f:
                part_head, _ = unpack(gzip.decompress(f.read()))
            parts[part] = {"start": part_head["start"], "years": part_head["years"]}
            found = [n[:-len(".sfwx.gz")] for n in names]
            if month == 1 and half == 1:
                tile_names = found
            elif found != tile_names:
                raise ValueError("part %s has other tiles than 01-1" % part)
    cube = np.stack([grid.quantise(m, 0.1) for m in middle])
    _write(os.path.join(out_dir, "map", "year.sfwx.gz"),
           _gz(_header("year", WORLD, years, list(range(12))),
               [("speed_p50", "m/s", 0.1, _world_grid(MAP_DEGREES), cube)]))
    index = {"provider": "era5", "model": "ERA5", "format": FORMAT, "created": created,
             "years": years, "credits": CREDITS, "notes": NOTES, "mapDegrees": MAP_DEGREES,
             "windDegrees": WIND_DEGREES, "tileDegrees": TILE, "everyHours": EVERY_HOURS,
             "parts": parts, "tiles": tile_names}
    _write(os.path.join(out_dir, "index.json"),
           json.dumps(index, separators=(",", ":")).encode())
    return index
