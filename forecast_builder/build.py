"""Build every file for one model run.

Up to three kinds of file, all in the SFWX format (docs/FORMAT.md),
gzipped. Which a model gets, and on what grid, is in models.py:

1. World files, for looking around: the whole world at 1 degree and at 2
   degrees, one file per forecast time, every 6 hours. Each point is the
   mean of the model's squares round it. (ECMWF, GFS)
2. Band tiles, for the area round a route: 5 x 5 degree tiles of sea at
   0.5 degrees, 3-hourly to 48 hours then 6-hourly to the model's end
   (15 days for ECMWF and GFS). One version per length in BAND_VERSIONS
   (2, 5, 7, 10 and 15 days) that the model reaches, so a phone downloads
   only as far ahead as it wants. (ECMWF, GFS, Copernicus global currents)
3. Coast squares, for detail near land: 1 x 1 degree squares at the
   model's full grid, with the same times up to the model's coast limit
   (ECMWF 7 days). (ECMWF 0.1 degrees, ICON-EU
   0.0625, AROME 0.025 plus an hourly version)

Output: OUT/main (index files, world files, band tiles) and OUT/coast/coast
(coast squares), so each can go on its own site if a host's file-count
limit needs it.
"""

import datetime as dt
import gzip
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import grid, models, seal
from .ecmwf import Source  # noqa: F401  (python -m forecast_builder, older callers)
from .models import forecast_hours  # noqa: F401
from .sfwx import MISSING, pack

FORMAT = 1  # bump when the files change in a way readers must know about
WORLD_DEGREES = (1, 2)
WORLD_EVERY_HOURS = 6
BAND_DEGREES = 5
# Band tile versions, by last hour: 2, 5, 7, 10 and 15 days. A model
# gets those up to its own end (Copernicus currents: 48, 120 and 168).
BAND_VERSIONS = (48, 120, 168, 240, 360)
WAVE_FILL_CELLS = 1
# World files are for looking around, so they keep only what the map
# draws, in coarser steps: layer -> scale.
WORLD_LAYERS = {"wind_u": 0.5, "wind_v": 0.5, "wave_height": 0.2, "wave_from": 10.0,
                "current_u": 0.1, "current_v": 0.1, "rain": 0.1}
# Sea-only layers: points that straddle the coast take the open sea next
# to them, so the shore doesn't read calm.
SEA_LAYERS = ("wave_height", "wave_period", "current_u", "current_v")
# Layers with nothing before this hour: they look back over time.
FIRST_HOUR = {"gust": 1, "rain": 1, "snow": 1, "rain_chance": 1, "rain_chance_day": 24}
# The ECMWF providers, as before (the app reads them).
PROVIDERS = models.ECMWF.providers


def band_versions_for(spec):
    """The band tile versions [spec]'s model gets: those up to its end."""
    if spec.band_versions:
        return tuple(spec.band_versions)
    return tuple(v for v in BAND_VERSIONS if v <= spec.max_hours)


def world_hours(hours):
    return [h for h in hours if h % WORLD_EVERY_HOURS == 0]


def header(spec, kind, area, hours, run_iso, created, degrees=None, credits=None,
           extra_notes=()):
    note = spec.notes[kind]
    return {
        "provider": spec.providers[kind], "model": spec.model, "run": run_iso,
        "created": created, "format": FORMAT, "kind": kind, "area": area,
        "hours": hours, "credits": credits if credits is not None else spec.credits,
        "notes": [note % degrees if kind == "world" else note] + list(extra_notes),
    }


def tail_note(tail):
    """The note for files whose later hours come from an earlier run."""
    if not tail:
        return ()
    return ("From hour %d on, the times come from the run of %s, which goes "
            "further ahead." % (tail["fromHour"], tail["run"]),)


def area(key, name, south, west, size):
    return {"key": key, "name": name, "south": south, "north": south + size,
            "west": west, "east": west + size}


def world_file(spec, g, fields, degrees, hour, run_iso, created, credits=None, extra_notes=()):
    """One world file (one forecast time) at [degrees]."""
    layers = []
    n = int(180 / degrees) + 1
    out_grid = {"lat0": -90.0, "lon0": -180.0, "dlat": float(degrees),
                "dlon": float(degrees), "rows": n, "cols": 2 * n - 1}
    for layer, scale in WORLD_LAYERS.items():
        if layer not in fields:
            continue
        units = spec.layers[layer][0]
        c = grid.coarse(fields[layer], degrees, direction=(layer == "wave_from"), step=g.step)
        layers.append((layer, units, scale, out_grid, grid.quantise(c, scale)[None]))
    h = header(spec, "world", area("world-%dd" % degrees, "World", -90, -180, 0), [hour],
               run_iso, created, degrees, credits, extra_notes)
    h["area"].update(north=90, east=180)
    return gzip.compress(seal.seal(pack(h, layers), seal.env_key()), 6, mtime=0)


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def _gz(header_, layers):
    return gzip.compress(seal.seal(pack(header_, layers), seal.env_key()), 6, mtime=0)


def build(out_dir, source, run, hours, only_band=None, only_coast=None,
          world=True, workers=4, log=print, spec=models.ECMWF, coast_base=None,
          coast_list=models.COAST_LIST):
    """Make every file for [run] of [spec]'s model from [source], which
    has .fields(hour) -> {layer: float array on its grid}, .sea() -> bool
    array (only needed for band tiles and "mask" coast squares) and .grid
    (known once a field has been read, for models whose grid comes with
    the data). Returns the index."""
    t0 = time.time()
    run_iso = run.strftime("%Y-%m-%dT%H:%M:%SZ")
    created = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    main, coast = os.path.join(out_dir, "main"), os.path.join(out_dir, "coast")
    world = world and spec.world
    cubes, got = {}, {layer: 0 for layer in spec.layers}
    world_sizes = {d: [] for d in WORLD_DEGREES}
    wh = set(world_hours(hours)) if world else set()
    lock = threading.Lock()
    state = {"grid": None}
    # A 06 or 18 UTC ECMWF run takes its later hours from the run before.
    tail = source.tail_info(hours) if hasattr(source, "tail_info") else None
    extra = tail_note(tail)

    def credits_now():
        return spec.credits

    def one(t):
        hour = hours[t]
        fields = {k: v for k, v in source.fields(hour).items() if k in spec.layers}
        if not fields:
            return t, set(), {}
        with lock:
            if state["grid"] is None:
                state["grid"] = source.grid
                shape = (len(hours), source.grid.rows, source.grid.cols)
                for layer in spec.layers:
                    cubes[layer] = np.full(shape, MISSING, dtype="<i2")
        g = state["grid"]
        for layer, vals in fields.items():
            if vals.shape != (g.rows, g.cols):
                raise RuntimeError("%s at hour %d is not on the run's grid" % (layer, hour))
            if layer in SEA_LAYERS:
                vals = grid.fill_from_neighbours(vals, WAVE_FILL_CELLS)
                fields[layer] = vals
            cubes[layer][t] = grid.quantise(vals, spec.layers[layer][1])
        sizes = {}
        if hour in wh:
            for d in WORLD_DEGREES:
                data = world_file(spec, g, fields, d, hour, run_iso, created, credits_now(),
                                  extra if tail and hour >= tail["fromHour"] else ())
                sizes[d] = write(os.path.join(main, "world", "r%d" % d, "f%03d.sfwx.gz" % hour), data)
        return t, set(fields), sizes

    if hasattr(source, "prefetch"):
        source.prefetch(hours)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for t, layers, sizes in pool.map(one, range(len(hours))):
            for layer in layers:
                got[layer] += 1
            for d, s in sizes.items():
                world_sizes[d].append(s)
    if not any(got.values()):
        raise RuntimeError("No %s data found for run %s" % (spec.model, run_iso))
    g = state["grid"]
    credits = credits_now()
    # Drop times at the end that have nothing (a run still being published).
    last = max(t for t in range(len(hours))
               if any((cubes[layer][t] != MISSING).any() for layer in cubes))
    hours = hours[:last + 1]
    for layer in cubes:
        cubes[layer] = cubes[layer][:last + 1]
        if got[layer] < len(hours) - sum(h < FIRST_HOUR.get(layer, 0) for h in hours):
            log("  %s: %d of %d forecast times missing" % (layer, len(hours) - got[layer], len(hours)))
    log("%s: downloaded and decoded %d forecast times in %.0f s on %r" % (
        spec.model, len(hours), time.time() - t0, g))
    def layers_for(south, west, size, stride, keep):
        out_grid = {"lat0": float(south), "lon0": float(west), "dlat": g.step * stride,
                    "dlon": g.step * stride}
        out = []
        for layer, (units, scale) in spec.layers.items():
            if not got[layer]:
                continue  # none at all this run
            c = g.cut(cubes[layer], south, west, size, stride)[keep]
            out.append((layer, units, scale, dict(out_grid, rows=c.shape[1], cols=c.shape[2]), c))
        return out

    every = list(range(len(hours)))
    common = [i for i, h in enumerate(hours) if h in set(spec.common(hours))]
    band_step = g.step * (spec.band_stride or 1)
    band_versions = band_versions_for(spec)

    def band(t):
        name, south, west = t
        a = area("band-" + name, "%s %g degree" % (spec.model, round(band_step, 4)),
                 south, west, BAND_DEGREES)
        sizes = {}
        for max_h in band_versions:
            keep = [i for i in common if hours[i] <= max_h]
            kept = [hours[i] for i in keep]
            data = _gz(header(spec, "band", a, kept, run_iso, created, credits=credits,
                              extra_notes=extra if tail and kept[-1] >= tail["fromHour"] else ()),
                       layers_for(south, west, BAND_DEGREES, spec.band_stride, keep))
            sizes[max_h] = write(os.path.join(main, "band", "%s.h%d.sfwx.gz" % (name, max_h)), data)
        return name, sizes

    # Coast versions: "" (the common times) and, for hourly models, "s1".
    coast_common = [i for i in common if hours[i] <= spec.coast_max_hours]
    coast_every = [i for i in every if hours[i] <= spec.coast_max_hours]
    coast_versions = {"": coast_common}
    if spec.hourly and len(coast_common) < len(coast_every):
        coast_versions["s1"] = coast_every

    def square(t):
        name, south, west = t
        if spec.coast == "list" and all(
                (g.cut(cubes[layer], south, west, 1) == MISSING).all()
                for layer in list(spec.layers)[:2]):
            return name, None  # inside the grid's box but outside the model's data
        a = area("coast-" + name, "%s %g degree" % (spec.model, g.step), south, west, 1)
        sizes = {}
        for v, keep in coast_versions.items():
            kept = [hours[i] for i in keep]
            data = _gz(header(spec, "coast", a, kept, run_iso, created, credits=credits,
                              extra_notes=extra if tail and kept[-1] >= tail["fromHour"] else ()),
                       layers_for(south, west, 1, 1, keep))
            sizes[v] = write(os.path.join(coast, "coast", "%s%s.sfwx.gz" % (
                name, "." + v if v else "")), data)
        return name, sizes

    band_todo, coast_todo = [], []
    if (spec.band_stride and not spec.band_land) or spec.coast == "mask":
        sea = source.sea()
    if spec.band_stride:
        band_todo = [t for t in grid.band_tiles(
                         None if spec.band_land else sea, BAND_DEGREES, g.step)
                     if not only_band or t[0] in only_band]
    if spec.coast == "mask":
        coast_todo = list(grid.coast_squares(sea))
    elif spec.coast == "list":
        coast_todo = list(models.listed_coast_squares(g, coast_list))
    if only_coast is not None:
        coast_todo = [t for t in coast_todo if t[0] in only_coast]
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
        band_done = list(pool.map(band, band_todo))
        coast_done = [(n, s) for n, s in pool.map(square, coast_todo) if s is not None]

    def avg(xs):
        return round(sum(xs) / len(xs)) if xs else 0

    sizes = {}
    if world:
        sizes.update({"world.r%d" % d: avg(world_sizes[d]) for d in WORLD_DEGREES})
    if spec.band_stride:
        sizes.update({"band.h%d" % v: avg([s[v] for _, s in band_done]) for v in band_versions})
    if spec.coast:
        for v in coast_versions:
            sizes["coast" + ("." + v if v else "")] = avg([s[v] for _, s in coast_done])
    index = {
        "provider": spec.provider, "model": spec.model, "format": FORMAT, "run": run_iso,
        "created": created, "hours": [hours[i] for i in common],
        "worldHours": sorted(wh & set(hours)),
        "worldDegrees": list(WORLD_DEGREES) if world else [],
        "bandDegrees": BAND_DEGREES if spec.band_stride else None,
        "bandStep": round(band_step, 6) if spec.band_stride else None,
        "bandVersions": list(band_versions) if spec.band_stride else [],
        "coastStep": g.step if spec.coast else None,
        "coastHours": [hours[i] for i in coast_common] if spec.coast else [],
        "coastVersions": {v: [hours[i] for i in keep] for v, keep in coast_versions.items() if v},
        "area": {"south": g.south, "north": round(g.north, 6),
                 "west": g.west, "east": round(g.east, 6)},
        "credits": credits,
        "averageBytes": sizes,
        "providers": spec.providers,
        "bandTiles": sorted(n for n, _ in band_done),
        "coastFile": "coast.json" if spec.coast else None,
    }
    if tail:
        index["tail"] = tail
    if coast_base is not None and spec.coast:
        index["coastBase"] = coast_base
    if spec.coast:
        write(os.path.join(main, "coast.json"), json.dumps(
            {"run": run_iso, "squares": sorted(n for n, _ in coast_done)},
            separators=(",", ":")).encode())
    # The index goes last, so a reader never sees it before the files.
    for name in spec.index_names:
        write(os.path.join(main, name), json.dumps(index, separators=(",", ":")).encode())
    total = sum(sum(s.values()) for _, s in band_done) + \
        sum(sum(s.values()) for _, s in coast_done) + sum(sum(v) for v in world_sizes.values())
    log("Wrote %d band tiles, %d coast squares, %d world files in %.0f s (%.0f MB)" % (
        len(band_done), len(coast_done), sum(len(v) for v in world_sizes.values()),
        time.time() - t0, total / 1e6))
    for k, v in sizes.items():
        log("  average %s: %.1f KB" % (k, v / 1024))
    return index
