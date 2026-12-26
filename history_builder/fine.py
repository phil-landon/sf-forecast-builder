"""Finer winds for passages of a few days (docs/HISTORY.md, "Fine files"):
every 3-hourly wind of each past month at 0.75 degrees, each year apart, in
small tiles, so only the water a passage crosses is downloaded.

- `winds/<MM>/<tile>.sfwx.gz` and `index.json`, on a site of their own.
"""

import datetime as dt
import gzip
import json
import os

import numpy as np

from forecast_builder import grid
from forecast_builder.sfwx import unpack

from . import build

EVERY_HOURS = 3
DEGREES, STRIDE = 0.75, 3
TILE = 7.5
SCALE = 0.5  # m/s
POINTS = int(TILE / DEGREES)


def tile_name(south, west):
    """The south-west corner without its half degree: 37.5 N 7.5 W is
    n37w007."""
    return "%s%02d%s%03d" % ("n" if south >= 0 else "s", int(abs(south)),
                             "e" if west >= 0 else "w", int(abs(west)))


def month_times(year, month):
    """The month's 3-hourly times and the first of the next month, so that
    two months meet. 29 February is left out: most years have none."""
    start = dt.datetime(year, month, 1)
    stop = dt.datetime(year + month // 12, month % 12 + 1, 1)
    n = (stop - start).days * 24 // EVERY_HOURS
    times = [start + dt.timedelta(hours=EVERY_HOURS * k) for k in range(n)]
    return [t for t in times if (t.month, t.day) != (2, 29)] + [stop]


def tiles(keep):
    """South-west corners of the tiles with any sea."""
    out = []
    for r in range(0, keep.shape[0] - 1, POINTS):
        for c in range(0, keep.shape[1] - 1, POINTS):
            if keep[r:r + POINTS + 1, c:c + POINTS + 1].any():
                out.append((-90 + r * DEGREES, -180 + c * DEGREES))
    return out


def wind_tile(month, corner, years, winds):
    """[winds] is one [2][times][rows][cols] world array of whole [SCALE]s
    per year."""
    south, west = corner
    r, c = int((south + 90) / DEGREES), int((west + 180) / DEGREES)
    g = {"lat0": float(south), "lon0": float(west), "dlat": DEGREES, "dlon": DEGREES,
         "rows": POINTS + 1, "cols": POINTS + 1}
    layers = []
    for year, wind in zip(years, winds):
        for k, name in enumerate(("wind_u", "wind_v")):
            cut = wind[k][:, r:r + POINTS + 1, c:c + POINTS + 1].astype("f4") * SCALE
            layers.append(("%s_%d" % (name, year), "m/s", SCALE, g, grid.quantise(cut, SCALE)))
    name = tile_name(south, west)
    area = {"key": name, "name": name, "south": south, "north": south + TILE,
            "west": west, "east": west + TILE}
    hours = [EVERY_HOURS * k for k in range(winds[0].shape[1])]
    return build._gz(build._header("winds", area, years, hours, month=month,
                                   start="%02d-01" % month), layers)


def build_month(out_dir, source, month, years=None, only_tiles=None, log=print):
    """Every tile of one month. Returns the size of each file."""
    last = source.last_time()
    held = build.years_for(month, years or build.whole_years(last), last)
    keep = tiles(source.land(STRIDE) < 0.5)
    if only_tiles:
        keep = [t for t in keep if tile_name(*t) in only_tiles]
    winds = []
    for year in held:
        times = month_times(year, month)
        # A few days at a time: the whole month at once is a lot of memory.
        parts = [np.round(source.winds(times[i:i + 40], (STRIDE,))[0] / SCALE).clip(-127, 127).astype("i1")
                 for i in range(0, len(times), 40)]
        winds.append(np.concatenate(parts, axis=1))
        log("%d-%02d read (%d times)" % (year, month, len(times)))
    sizes = []
    for corner in keep:
        path = os.path.join(out_dir, "winds", "%02d" % month, tile_name(*corner) + ".sfwx.gz")
        sizes.append(build._write(path, wind_tile(month, corner, held, winds)))
    log("month %02d: %d fine files, average %d KB, %d MB in all" % (
        month, len(sizes), sum(sizes) / max(1, len(sizes)) // 1024, sum(sizes) // 1024 ** 2))
    return sizes


def finish(out_dir, created=None):
    """The index, from the months already in [out_dir]. Raises if a month is
    missing, or has other years or tiles than the rest."""
    created = created or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    names, years, parts = None, None, {}
    for month in range(1, 13):
        folder = os.path.join(out_dir, "winds", "%02d" % month)
        files = sorted(os.listdir(folder))
        with open(os.path.join(folder, files[0]), "rb") as f:
            head, _ = unpack(gzip.decompress(f.read()))
        parts["%02d" % month] = {"start": head["start"], "years": head["years"]}
        # January to March may also hold the year after the last whole one.
        if month == 12:
            years = head["years"]
        found = [n[:-len(".sfwx.gz")] for n in files]
        if names not in (None, found):
            raise ValueError("month %02d has other tiles than 01" % month)
        names = found
    for part, p in parts.items():
        if p["years"][:len(years)] != years:
            raise ValueError("month %s has years %s, not %s" % (part, p["years"], years))
    index = {"provider": "era5-fine", "model": "ERA5", "format": build.FORMAT, "created": created,
             "years": years, "credits": build.CREDITS, "notes": build.NOTES,
             "windDegrees": DEGREES, "tileDegrees": TILE, "everyHours": EVERY_HOURS,
             "parts": parts, "tiles": names}
    build._write(os.path.join(out_dir, "index.json"),
                 json.dumps(index, separators=(",", ":")).encode())
    return index
