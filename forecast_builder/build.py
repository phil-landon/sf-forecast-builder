"""Build every file from one ECMWF run.

Three kinds of file, all in the SFWX format (docs/FORMAT.md), gzipped:

1. World files, for looking around: the whole world at 1 degree and at 2
   degrees, one file per forecast time, every 6 hours. Each point is the
   mean of the 0.1 degree squares round it.
2. Band tiles, for the area round a route: 5 x 5 degree tiles of sea at
   0.5 degrees (every 5th 0.1 degree point), 3-hourly to 48 hours then
   6-hourly to 168. Two versions: up to 48 hours, and the whole week.
3. Coast squares, for detail near land: 1 x 1 degree squares at the full
   0.1 degrees, for squares with sea and land within one square of them,
   with the same times as the band tiles.

Output: OUT/main (index files, world files, band tiles) and OUT/coast
(coast squares), so each fits a host's file-count limit.
"""

import datetime as dt
import gzip
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import ecmwf, grid
from .sfwx import MISSING, pack

FORMAT = 1  # bump when the files change in a way readers must know about
WORLD_DEGREES = (1, 2)
WORLD_EVERY_HOURS = 6
BAND_DEGREES = 5
BAND_STRIDE = 5  # 0.5 degrees
BAND_VERSIONS = (48, 168)
WAVE_FILL_CELLS = 1
# World files are for looking around, so they keep only what the map
# draws, in coarser steps: layer -> scale.
WORLD_LAYERS = {"wind_u": 0.5, "wind_v": 0.5, "wave_height": 0.2, "wave_from": 10.0}

NOTES = {
    "world": "ECMWF IFS averaged to %d degree(s), every 6 hours. For an "
             "overview only: coasts, headlands and small features are not in it.",
    "band": "ECMWF IFS at 0.5 degrees (about 55 km), every 3 hours for 2 days, "
            "then every 6 hours. Coastal detail is in the coast squares.",
    "coast": "ECMWF IFS at 0.1 degrees (about 9 km). Points that straddle the "
             "coast mix land and sea, so wind right at the shore can read light; "
             "waves on such points are taken from the open sea next to them.",
}


def forecast_hours(max_hours=168):
    """3-hourly to 48 hours, then 6-hourly."""
    return [h for h in range(0, max_hours + 1, 3) if h <= 48 or h % 6 == 0]


def world_hours(hours):
    return [h for h in hours if h % WORLD_EVERY_HOURS == 0]


class Source:
    """Reads one hour's fields from ECMWF. Tests swap in a fake."""

    def __init__(self, run):
        self.run = run
        self._index = {}

    def _entries(self, stream, hour):
        key = (stream, hour)
        if key not in self._index:
            self._index[key] = ecmwf.index(self.run, stream, hour)
        return self._index[key]

    def field(self, stream, names, hour):
        entries = self._entries(stream, hour)
        if not entries:
            return None
        name = ecmwf.pick(names, entries)
        if name is None:
            return None
        raw = ecmwf.fetch(ecmwf.url(self.run, stream, hour), entries[name])
        return None if raw is None else grid.decode_global(raw)

    def land_mask(self):
        stream, name = ecmwf.LAND_MASK
        for hour in (0, 3, 6):
            f = self.field(stream, (name,), hour)
            if f is not None:
                return f >= 0.5
        raise RuntimeError("No land-sea mask in this run")


def hour_fields(source, hour):
    """{layer: float32 global array} for one forecast hour (missing layers
    left out)."""
    out = {}
    for layer, (stream, names, _, _) in ecmwf.LAYERS.items():
        if layer == "gust" and hour == 0:
            continue  # "strongest since the last step" means nothing at the start
        vals = source.field(stream, names, hour)
        if vals is None:
            continue
        if layer in ("wave_height", "wave_period"):
            vals = grid.fill_from_neighbours(vals, WAVE_FILL_CELLS)
        out[layer] = vals
    return out


# Each kind of file names its own provider, so a reader can tell them
# apart (and rank their grids) from the file alone.
PROVIDERS = {"world": "ecmwf-map", "band": "ecmwf-band", "coast": "ecmwf-coast"}


def header(kind, area, hours, run_iso, created, degrees=None):
    return {
        "provider": PROVIDERS[kind], "model": "ECMWF", "run": run_iso, "created": created,
        "format": FORMAT, "kind": kind, "area": area, "hours": hours,
        "credits": ecmwf.CREDITS,
        "notes": [NOTES[kind] % degrees if kind == "world" else NOTES[kind]],
    }


def area(key, name, south, west, size):
    return {"key": key, "name": name, "south": south, "north": south + size,
            "west": west, "east": west + size}


def world_file(fields, degrees, hour, run_iso, created):
    """One world file (one forecast time) at [degrees]."""
    layers = []
    n = int(180 / degrees) + 1
    g = {"lat0": -90.0, "lon0": -180.0, "dlat": float(degrees), "dlon": float(degrees),
         "rows": n, "cols": 2 * n - 1}
    for layer, scale in WORLD_LAYERS.items():
        if layer not in fields:
            continue
        units = ecmwf.LAYERS[layer][2]
        c = grid.coarse(fields[layer], degrees, direction=(layer == "wave_from"))
        layers.append((layer, units, scale, g, grid.quantise(c, scale)[None]))
    h = header("world", area("world-%dd" % degrees, "World", -90, -180, 0), [hour],
               run_iso, created, degrees)
    h["area"].update(north=90, east=180)
    return gzip.compress(pack(h, layers), 6, mtime=0)


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def build(out_dir, source, run, hours, only_band=None, only_coast=None,
          world=True, workers=4, log=print):
    """Make every file for [run] from [source]. Returns the main index."""
    t0 = time.time()
    run_iso = run.strftime("%Y-%m-%dT%H:%M:%SZ")
    created = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    main, coast = os.path.join(out_dir, "main"), os.path.join(out_dir, "coast")
    sea = ~source.land_mask()
    cubes = {layer: np.full((len(hours), grid.ROWS, grid.COLS), MISSING, dtype="<i2")
             for layer in ecmwf.LAYERS}
    got = {layer: 0 for layer in ecmwf.LAYERS}
    world_sizes = {d: [] for d in WORLD_DEGREES}
    wh = set(world_hours(hours)) if world else set()

    def one(t):
        hour = hours[t]
        fields = hour_fields(source, hour)
        for layer, vals in fields.items():
            cubes[layer][t] = grid.quantise(vals, ecmwf.LAYERS[layer][3])
        sizes = {}
        if hour in wh and fields:
            for d in WORLD_DEGREES:
                data = world_file(fields, d, hour, run_iso, created)
                sizes[d] = write(os.path.join(main, "world", "r%d" % d, "f%03d.sfwx.gz" % hour), data)
        return t, set(fields), sizes

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for t, layers, sizes in pool.map(one, range(len(hours))):
            for layer in layers:
                got[layer] += 1
            for d, s in sizes.items():
                world_sizes[d].append(s)
    if not any(got.values()):
        raise RuntimeError("No data found for run %s" % run_iso)
    # Drop times at the end that have nothing (a run still being published).
    last = max(t for t in range(len(hours))
               if any((cubes[layer][t] != MISSING).any() for layer in cubes))
    hours = hours[:last + 1]
    for layer in cubes:
        cubes[layer] = cubes[layer][:last + 1]
        if got[layer] < len(hours) - (1 if layer == "gust" else 0):
            log("  %s: %d of %d forecast times missing" % (layer, len(hours) - got[layer], len(hours)))
    log("Downloaded and decoded %d forecast times in %.0f s" % (len(hours), time.time() - t0))

    def layers_for(south, west, size, stride):
        g = {"lat0": float(south), "lon0": float(west), "dlat": grid.STEP * stride,
             "dlon": grid.STEP * stride}
        out = []
        for layer, (_, _, units, scale) in ecmwf.LAYERS.items():
            c = grid.cut(cubes[layer], south, west, size, stride)
            out.append((layer, units, scale, dict(g, rows=c.shape[1], cols=c.shape[2]), c))
        return out

    def band(t):
        name, south, west = t
        ls = layers_for(south, west, BAND_DEGREES, BAND_STRIDE)
        a = area("band-" + name, "ECMWF 0.5 degree", south, west, BAND_DEGREES)
        sizes = {}
        for max_h in BAND_VERSIONS:
            keep = [i for i, h in enumerate(hours) if h <= max_h]
            data = gzip.compress(pack(header("band", a, [hours[i] for i in keep], run_iso, created),
                                      [(n, u, s, g, c[keep]) for n, u, s, g, c in ls]), 6, mtime=0)
            sizes[max_h] = write(os.path.join(main, "band", "%s.h%d.sfwx.gz" % (name, max_h)), data)
        return name, sizes

    def square(t):
        name, south, west = t
        a = area("coast-" + name, "ECMWF 0.1 degree", south, west, 1)
        data = gzip.compress(pack(header("coast", a, hours, run_iso, created),
                                  layers_for(south, west, 1, 1)), 6, mtime=0)
        return name, write(os.path.join(coast, "coast", "%s.sfwx.gz" % name), data)

    band_todo = [t for t in grid.band_tiles(sea, BAND_DEGREES) if not only_band or t[0] in only_band]
    coast_todo = [t for t in grid.coast_squares(sea) if only_coast is None or t[0] in only_coast]
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
        band_done = list(pool.map(band, band_todo))
        coast_done = list(pool.map(square, coast_todo))

    def avg(xs):
        return round(sum(xs) / len(xs)) if xs else 0

    index = {
        "provider": "ecmwf-0p1", "model": "ECMWF", "format": FORMAT, "run": run_iso,
        "created": created, "hours": hours, "worldHours": sorted(wh & set(hours)),
        "worldDegrees": list(WORLD_DEGREES) if world else [],
        "bandDegrees": BAND_DEGREES, "bandStep": grid.STEP * BAND_STRIDE,
        "bandVersions": list(BAND_VERSIONS), "coastStep": grid.STEP,
        "credits": ecmwf.CREDITS,
        "averageBytes": {
            **{"world.r%d" % d: avg(world_sizes[d]) for d in WORLD_DEGREES},
            **{"band.h%d" % v: avg([s[v] for _, s in band_done]) for v in BAND_VERSIONS},
            "coast": avg([s for _, s in coast_done]),
        },
        "providers": PROVIDERS,
        "bandTiles": sorted(n for n, _ in band_done),
        "coastFile": "coast.json",
    }
    write(os.path.join(main, "coast.json"), json.dumps(
        {"run": run_iso, "squares": sorted(n for n, _ in coast_done)},
        separators=(",", ":")).encode())
    # The index goes last, so a reader never sees it before the files.
    write(os.path.join(main, "ecmwf-0p1.json"), json.dumps(index, separators=(",", ":")).encode())
    total = sum(sum(s.values()) for _, s in band_done) + sum(s for _, s in coast_done) + \
        sum(sum(v) for v in world_sizes.values())
    log("Wrote %d band tiles, %d coast squares, %d world files in %.0f s (%.0f MB)" % (
        len(band_done), len(coast_done), sum(len(v) for v in world_sizes.values()),
        time.time() - t0, total / 1e6))
    for k, v in index["averageBytes"].items():
        log("  average %s: %.1f KB" % (k, v / 1024))
    return index
