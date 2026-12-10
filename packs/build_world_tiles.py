"""Build worldwide forecast tiles (GFS or ECMWF): wind, gusts and waves for every sea.

Plain English: the Solent packs (build_forecast_pack.py) cover one small
box each. A passage can now leave every area pack and cross open sea, so the
app also needs a forecast for anywhere in the world. Making one pack per
area doesn't scale, so this tool cuts the whole world into squares ("tiles")
of 5 by 5 degrees (about 300 by 300 nautical miles at the equator, less
east-west further north) once per model run. The app downloads only the
tiles along or near the route and keeps them on the phone, so the forecast
still works at sea with no signal.

What is in a tile: the same layers as a Solent GFS pack (wind east and north
parts, gust, wave height, period and direction), on GFS's own 0.25 degree
grid (about 28 km), every 3 hours out to 5 days. The squares along a tile's
edge are repeated in the next tile, so the app can blend between grid
points anywhere without needing two tiles at once.

Every tile is an ordinary forecast pack (.sfwx, format version 2, see the
top of build_forecast_pack.py), so the app reads it with the code it already
has. Each pack's "area" is the tile. Values are stored a little coarser than
the Solent pack (wind to 0.1 m/s, 0.2 knots; waves to 0.1 m), which is far
finer than the 28 km grid can be trusted to, and rows are stored as changes
from square to square ("delta"), which compresses much better.

Sizes are kept small for metered connections: each tile is written in
several trimmed, gzip-compressed versions named
  <tile>.h<hours>.s<step>.sfwx.gz   hours 48 or 120; step 3 or 6
and the app picks the smallest one that holds what its Download options
ask for (24 hours gets the 48-hour version, 72 the 120-hour one, and hourly
steps get 3-hourly: open-sea passages don't need more). Only four versions
and no uncompressed one, to keep the number of files down: about 2,200
tiles x 4 = 8,800 files, well under the 20,000 a free Cloudflare Pages site
may hold. Measured on the 7 Dec 2026 12Z run: an average tile is 11 KB for
2 days at 6-hour steps, 45 KB for 5 days at 3-hour steps.

Tiles that are all land (by GFS's own land mask, which counts big lakes as
water) are left out. A small "what's new" file, gfs.json, names the run, the
tiles that exist and how big each version is, so the app can say how much a
download will cost before it starts.

Data, two models (--model), each published to its own site:
  * gfs (default): NOAA GFS 0.25 degree (wind, gusts) and GFS-Wave global
    0.25 degree (waves), read from NOAA's free copy on Amazon S3, as in
    build_forecast_pack. Credit: "NOAA National Weather Service (GFS,
    GFS-Wave)", no endorsement.
  * ecmwf: ECMWF IFS open data 0.25 degree (wind, gusts, and waves from
    its wave model on the same grid), CC BY 4.0, read from the Google Cloud
    copy (see Ecmwf in build_forecast_pack). Land mask: ECMWF's own "lsm".
    00 and 12 UTC runs only.

Usage:
  python3 build_world_tiles.py OUT_DIR [--model gfs|ecmwf]
         [--run 2026-12-07T12] [--hours 120]
         [--keep-online URL] [--only n50w005,n45w010]
  OUT_DIR gets <model>.json and a folder "<model>" with the tiles.
  --keep-online: stop (and say so) if the site at URL already has this run.
  --only: build just these tiles (for quick tests).
Needs: pip install eccodes eccodeslib numpy
"""

import argparse
import datetime as dt
import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import eccodes
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_forecast_pack import (  # noqa: E402  (shared helpers)
    MISSING, Ecmwf, Gfs, IconEu, delta_rows, ecmwf_param, exists, fetch,
    fetch_cached, read_ecmwf_index, read_idx)

TILE_DEG = 5
STEP_DEG = 0.25
TRIM_HOURS = (48, 120)
TRIM_STEPS = (3, 6)

# Layer name -> (file kind, GRIB "VAR:level", units, scale)
LAYERS = {
    "wind_u": ("atmos", "UGRD:10 m above ground", "m/s", 0.1),
    "wind_v": ("atmos", "VGRD:10 m above ground", "m/s", 0.1),
    "gust": ("atmos", "GUST:surface", "m/s", 0.2),
    "wave_height": ("wave", "HTSGW:surface", "m", 0.1),
    "wave_period": ("wave", "PERPW:surface", "s", 0.5),
    "wave_from": ("wave", "DIRPW:surface", "deg", 5.0),
}
# Squares the wave model calls land (coasts, harbours) take the mean of
# open-sea neighbours, this many squares out. Cautious: sheltered water
# shows the open-sea waves next to it.
WAVE_FILL_CELLS = 1

CREDITS = Gfs.credits
NOTES = [
    "Worldwide forecast tile: GFS on a 0.25 degree grid (about 28 km), "
    "every 3 hours. Local effects such as sea breezes and headlands are "
    "not in it.",
    "Waves near the coast are taken from the nearest open-sea square of the "
    "wave model, so they are often overstated in sheltered water.",
]


# ECMWF: layer name -> (stream, short name, units, scale); same scales.
ECMWF_LAYERS = {
    "wind_u": ("oper", "10u", "m/s", 0.1),
    "wind_v": ("oper", "10v", "m/s", 0.1),
    "gust": ("oper", "10fg", "m/s", 0.2),
    "wave_height": ("wave", "swh", "m", 0.1),
    "wave_period": ("wave", "pp1d", "s", 0.5),
    "wave_from": ("wave", "mwd", "deg", 5.0),
}
ECMWF_NOTES = [
    "Worldwide forecast tile: ECMWF on a 0.25 degree grid (about 28 km), "
    "every 3 hours. Local effects such as sea breezes and headlands are "
    "not in it.",
    NOTES[1],
]


class Model:
    """What differs between the models: where the files are and what the
    fields are called. Everything else (tiles, packing) is shared."""

    def __init__(self, key):
        self.key = key
        self.provider = key + "-world"
        if key == "gfs":
            self.name, self.layers, self.credits, self.notes = "GFS", LAYERS, CREDITS, NOTES
            self.run_every, self.kinds = 6, ("atmos", "wave")
        else:
            self.name, self.layers = "ECMWF", ECMWF_LAYERS
            self.credits, self.notes = Ecmwf.credits, ECMWF_NOTES
            self.run_every, self.kinds = Ecmwf.run_every, ("oper", "wave")
            self.ecmwf = Ecmwf()

    def url(self, run, kind, hour):
        if self.key == "gfs":
            return url(run, kind, hour)
        return self.ecmwf.url(run, kind, hour)

    def index(self, run, kind, hour):
        """{field name: (start, end)} for one file, or None if missing."""
        if self.key == "gfs":
            idx = fetch(url(run, kind, hour) + ".idx")
            return None if idx is None else {n: (a, b) for a, b, n in read_idx(idx.decode())}
        idx = fetch(self.ecmwf.index_url(run, kind, hour))
        return None if idx is None else read_ecmwf_index(idx.decode())

    def index_exists(self, run, kind, hour):
        if self.key == "gfs":
            return exists(url(run, kind, hour) + ".idx")
        return exists(self.ecmwf.index_url(run, kind, hour))

    def latest_run(self, last_hour):
        now = dt.datetime.now(dt.timezone.utc)
        run = now.replace(minute=0, second=0, microsecond=0,
                          hour=now.hour // self.run_every * self.run_every)
        for _ in range(48 // self.run_every):
            if all(self.index_exists(run, k, last_hour) for k in self.kinds):
                return run
            run -= dt.timedelta(hours=self.run_every)
        raise RuntimeError("No complete %s run found in the last two days." % self.name)

    def land_field(self):
        """The (file kind, field name) of the land fraction."""
        return ("atmos", "LAND:surface") if self.key == "gfs" else ("oper", "lsm")


def url(run, kind, hour):
    d, h = run.strftime("%Y%m%d"), run.strftime("%H")
    if kind == "atmos":
        return "%s/gfs.%s/%s/atmos/gfs.t%sz.pgrb2.0p25.f%03d" % (Gfs.bucket, d, h, h, hour)
    return "%s/gfs.%s/%s/wave/gridded/gfswave.t%sz.global.0p25.f%03d.grib2" % (
        Gfs.bucket, d, h, h, hour)


def decode_global(grib_bytes):
    """One global 0.25 degree field as [721 rows south first][1441 cols]
    from 180 W to 180 E (the last column repeats the first), NaN = none."""
    gid = eccodes.codes_new_from_message(grib_bytes)
    try:
        eccodes.codes_set(gid, "missingValue", 1e20)
        ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
        vals = eccodes.codes_get_values(gid).reshape(nj, ni)
        lat1 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
        lon1 = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
        dlon = eccodes.codes_get(gid, "iDirectionIncrementInDegrees")
    finally:
        eccodes.codes_release(gid)
    if (ni, nj) != (1440, 721) or abs(dlon - STEP_DEG) > 1e-6:
        raise RuntimeError("Unexpected grid %dx%d step %s" % (ni, nj, dlon))
    if lat1 > 0:
        vals = vals[::-1]
    vals = np.where(vals > 1e19, np.nan, vals).astype(np.float32)
    # Columns start at lon1 (0 for GFS): roll so 180 W comes first.
    first = int(round(((-180 - lon1) % 360) / STEP_DEG))
    vals = np.roll(vals, -first, axis=1)
    return np.concatenate([vals, vals[:, :1]], axis=1)


def fill_waves(vals, cells):
    """Missing squares next to the sea take the mean of their neighbours."""
    out = vals.copy()
    for _ in range(cells):
        miss = np.isnan(out)
        if not miss.any():
            break
        p = np.pad(out, 1, constant_values=np.nan)
        stack = np.stack([p[1 + dr:p.shape[0] - 1 + dr, 1 + dc:p.shape[1] - 1 + dc]
                          for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc])
        have = ~np.isnan(stack)
        n = have.sum(axis=0)
        mean = np.where(n > 0, np.nansum(stack, axis=0) / np.maximum(n, 1), np.nan)
        out = np.where(miss & (n > 0), mean, out)
    return out


def fetch_hour(model, run, hour):
    """All layers for one forecast hour, packed to int16 with each scale."""
    out = {}
    for kind in model.kinds:
        entries = model.index(run, kind, hour)
        if entries is None:
            continue
        u = model.url(run, kind, hour)
        for layer, (k, var, _, scale) in model.layers.items():
            if model.key == "ecmwf":
                var = ecmwf_param(var, entries)
            if k != kind or var not in entries:
                continue
            if model.key == "ecmwf" and layer == "gust" and hour == 0:
                continue  # "gust in the last 3 hours" is 0 at the start
            vals = decode_global(fetch(u, entries[var]))
            if layer == "wave_from":
                pass  # directions: never averaged, left as they are
            elif layer.startswith("wave"):
                vals = fill_waves(vals, WAVE_FILL_CELLS)
            packed = np.round(vals / scale)
            out[layer] = np.where(np.isnan(packed), MISSING,
                                  np.clip(packed, -32767, 32767)).astype("<i2")
    return out


def sea_mask(model, run):
    """True where the model says sea or lake (land fraction under a half)."""
    kind, name = model.land_field()
    for hour in (0, 3, 6):  # ECMWF puts its land mask in some hours only
        entries = model.index(run, kind, hour) or {}
        if name in entries:
            return decode_global(fetch(model.url(run, kind, hour), entries[name])) < 0.5
    raise RuntimeError("No land mask in %s run" % model.name)


def tile_name(south, west):
    return "%s%02d%s%03d" % ("n" if south >= 0 else "s", abs(south),
                             "e" if west >= 0 else "w", abs(west))


def tiles(sea):
    """(name, south, west, row0, col0) of every tile with some sea."""
    n = int(TILE_DEG / STEP_DEG)
    for south in range(-90, 90, TILE_DEG):
        for west in range(-180, 180, TILE_DEG):
            r0 = int((south + 90) / STEP_DEG)
            c0 = int((west + 180) / STEP_DEG)
            if sea[r0:r0 + n + 1, c0:c0 + n + 1].any():
                yield tile_name(south, west), south, west, r0, c0


def tile_bytes(header, cubes, keep):
    """One tile's .sfwx (version 2, delta rows) with the forecast times at
    indices `keep`."""
    layers, blobs, offset = [], [], 0
    for layer, units, scale, grid, cube in cubes:
        blob = delta_rows(np.ascontiguousarray(cube[keep])).tobytes()
        layers.append({"name": layer, "units": units, "scale": scale, "grid": grid,
                       "offset": offset, "bytes": len(blob), "encoding": "delta"})
        blobs.append(blob)
        offset += len(blob)
    h = dict(header, hours=[header["hours"][i] for i in keep], layers=layers)
    head = json.dumps(h, separators=(",", ":")).encode()
    return b"SFWX" + (2).to_bytes(2, "little") + len(head).to_bytes(4, "little") + head + b"".join(blobs)


def trimmed_indices(hours, max_hours, step):
    return [i for i, h in enumerate(hours) if h <= max_hours and h % step == 0]


def online_run(site, model_key="gfs"):
    try:
        raw = fetch(site.rstrip("/") + "/%s.json" % model_key, tries=2)
        return json.loads(raw).get("run") if raw else None
    except Exception:
        return None


def build(out_dir, run_text, max_hours, keep_online=None, only=None, model_key="gfs"):
    model = Model(model_key)
    hours = list(range(0, max_hours + 1, 3))
    if run_text:
        run = dt.datetime.strptime(run_text, "%Y-%m-%dT%H").replace(tzinfo=dt.timezone.utc)
    else:
        run = model.latest_run(hours[-1])
    run_iso = run.strftime("%Y-%m-%dT%H:%M:%SZ")
    if keep_online and online_run(keep_online, model.key) == run_iso:
        print("World tiles for run %s are already online: nothing to do" % run_iso)
        return False
    t0 = time.time()
    print("Using %s run %s, %d forecast times" % (model.name, run.strftime("%Y-%m-%d %HZ"), len(hours)))
    sea = sea_mask(model, run)
    with ThreadPoolExecutor(max_workers=8) as pool:
        per_hour = list(pool.map(lambda h: fetch_hour(model, run, h), hours))
    while hours and not per_hour[-1]:
        hours, per_hour = hours[:-1], per_hour[:-1]
    if not hours:
        raise RuntimeError("No data found for %s run %s" % (model.name, run_iso))
    print("  downloaded and decoded in %.0f s" % (time.time() - t0))
    shape = sea.shape
    cubes = {}
    for layer in model.layers:
        cube = np.full((len(hours),) + shape, MISSING, dtype="<i2")
        for t, fields in enumerate(per_hour):
            if layer in fields:
                cube[t] = fields[layer]
        missing = sum(1 for f in per_hour if layer not in f)
        if missing:
            print("  %s: %d forecast times missing" % (layer, missing))
        cubes[layer] = cube
    del per_hour

    n = int(TILE_DEG / STEP_DEG) + 1

    def cut(t):
        name, south, west, r0, c0 = t
        grid = {"lat0": float(south), "lon0": float(west), "dlat": STEP_DEG,
                "dlon": STEP_DEG, "rows": n, "cols": n}
        return [(layer, units, scale, grid, cubes[layer][:, r0:r0 + n, c0:c0 + n])
                for layer, (_, _, units, scale) in model.layers.items()]

    todo = [t for t in tiles(sea) if not only or t[0] in only]
    write_tiles(out_dir, model.key, model.provider, model.name, run_iso, hours,
                todo, cut, model.credits, model.notes, t0)
    return True


def write_tiles(out_dir, key, provider, name, run_iso, hours, todo, cut,
                credits, notes, t0):
    """Write every tile in [todo] ((name, south, west, ...) each; [cut]
    gives its layers) in each trimmed version, and the "what's new" file
    <key>.json."""
    folder = os.path.join(out_dir, key)
    os.makedirs(folder, exist_ok=True)
    created = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def write_tile(t):
        tile, south, west = t[0], t[1], t[2]
        tile_cubes = cut(t)
        header = {
            "provider": provider, "model": name, "run": run_iso, "created": created,
            "area": {"key": "world-" + tile, "name": "Worldwide " + name, "south": south,
                     "north": south + TILE_DEG, "west": west, "east": west + TILE_DEG},
            "hours": hours, "credits": credits, "notes": notes,
        }
        sizes = {}
        for max_h in TRIM_HOURS:
            for step in TRIM_STEPS:
                keep = trimmed_indices(hours, max_h, step)
                data = gzip.compress(tile_bytes(header, tile_cubes, keep), 6, mtime=0)
                with open(os.path.join(folder, "%s.h%d.s%d.sfwx.gz" % (tile, max_h, step)), "wb") as f:
                    f.write(data)
                sizes[(max_h, step)] = len(data)
        return tile, sizes

    names, totals = [], {}
    # gzip lets other threads run while it works, so this uses every core.
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
        for tile, sizes in pool.map(write_tile, todo):
            names.append(tile)
            for k, v in sizes.items():
                totals[k] = totals.get(k, 0) + v
    if not names:
        raise RuntimeError("No tiles written")
    sizes = {"h%d.s%d" % k: round(v / len(names)) for k, v in totals.items()}
    meta = {
        "provider": provider, "model": name, "run": run_iso, "created": created,
        "tileDegrees": TILE_DEG, "hours": hours, "credits": credits,
        "averageBytes": sizes, "tiles": sorted(names),
    }
    with open(os.path.join(out_dir, key + ".json"), "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    print("Wrote %d tiles (%d files) in %.0f s" % (len(names), len(names) * len(totals), time.time() - t0))
    for k in sorted(sizes, key=sizes.get):
        print("  average tile %s: %.0f KB" % (k, sizes[k] / 1024))
    print("  total: %.0f MB" % (sum(totals.values()) / 1e6))


# ---------------------------------------------------------------- ICON-EU

# ICON-EU's 7 km squares are kept at every 2nd one in the tiles (0.125
# degrees, about 14 km north-south and 8-11 km east-west in Europe). Like
# any weather model it only resolves features several squares across, and
# full-size tiles would be about four times bigger. The Solent pack keeps
# every square.
ICON_STRIDE = 2
ICON_STEP = IconEu.step * ICON_STRIDE
ICON_LAYERS = {"wind_u": ("m/s", 0.1), "wind_v": ("m/s", 0.1), "gust": ("m/s", 0.2)}
ICON_NOTES = [
    "European forecast tile: DWD ICON-EU, kept at every 2nd square of its "
    "7 km grid (about 14 km), every 3 hours. No waves: those come from "
    "ECMWF or GFS.",
]


def icon_tiles(sea, domain=IconEu.domain):
    """(name, south, west, row0, col0) of each 5 degree tile that lies
    wholly inside ICON-EU's grid and has some sea. [sea] is on the kept
    (every 2nd) grid, south row first."""
    s0, n0, w0, e0 = domain
    n = int(round(TILE_DEG / ICON_STEP))
    for south in range(int(np.ceil(s0 / TILE_DEG)) * TILE_DEG, int(n0) - TILE_DEG + 1, TILE_DEG):
        for west in range(int(np.ceil(w0 / TILE_DEG)) * TILE_DEG, int(e0) - TILE_DEG + 1, TILE_DEG):
            r0 = int(round((south - s0) / ICON_STEP))
            c0 = int(round((west - w0) / ICON_STEP))
            if south + TILE_DEG > n0 or west + TILE_DEG > e0:
                continue
            if sea[r0:r0 + n + 1, c0:c0 + n + 1].any():
                yield tile_name(south, west), south, west, r0, c0


def icon_sea(provider, run, box):
    """Where ICON-EU says sea or lake (land fraction under a half), on the
    kept grid; None (keep every tile) if its land file can't be read."""
    try:
        data = fetch_cached(provider.land_url(run), provider.cache)
        if data is not None:
            land, _ = provider.regridder(run).cut(provider.regular(run, data), box)
            return land[::ICON_STRIDE, ::ICON_STRIDE] < 0.5
    except Exception as e:  # noqa: BLE001 (any failure: keep every tile)
        print("  ICON-EU land mask unreadable (%s): keeping every tile" % e)
    return None


def build_icon(out_dir, run_text, max_hours, keep_online=None, only=None):
    provider = IconEu()
    hours = list(range(0, max_hours + 1, 3))
    if run_text:
        run = dt.datetime.strptime(run_text, "%Y-%m-%dT%H").replace(tzinfo=dt.timezone.utc)
    else:
        run = provider.latest_run(hours[-1])
    run_iso = run.strftime("%Y-%m-%dT%H:%M:%SZ")
    if keep_online and online_run(keep_online, provider.key) == run_iso:
        print("ICON-EU tiles for run %s are already online: nothing to do" % run_iso)
        return False
    t0 = time.time()
    print("Using ICON-EU run %s, %d forecast times" % (run.strftime("%Y-%m-%d %HZ"), len(hours)))
    s0, n0, w0, e0 = IconEu.domain
    box = (s0, n0, w0, e0)

    def one(h):
        out = {}
        for layer, (vals, _) in provider.grids_for_hour(run, h, box).items():
            vals = vals[::ICON_STRIDE, ::ICON_STRIDE]
            packed = np.round(vals / ICON_LAYERS[layer][1])
            out[layer] = np.where(np.isnan(packed), MISSING,
                                  np.clip(packed, -32767, 32767)).astype("<i2")
        return out

    with ThreadPoolExecutor(max_workers=8) as pool:
        per_hour = list(pool.map(one, hours))
    while hours and not per_hour[-1]:
        hours, per_hour = hours[:-1], per_hour[:-1]
    if not hours:
        raise RuntimeError("No data found for ICON-EU run %s" % run_iso)
    print("  downloaded and decoded in %.0f s" % (time.time() - t0))
    shape = next(f["wind_u"].shape for f in per_hour if "wind_u" in f)
    cubes = {}
    for layer in ICON_LAYERS:
        cube = np.full((len(hours),) + shape, MISSING, dtype="<i2")
        for t, fields in enumerate(per_hour):
            if layer in fields:
                cube[t] = fields[layer]
        cubes[layer] = cube
    del per_hour
    sea = icon_sea(provider, run, box)
    if sea is None or sea.shape != shape:
        sea = np.ones(shape, bool)
    n = int(round(TILE_DEG / ICON_STEP)) + 1

    def cut(t):
        _, south, west, r0, c0 = t
        grid = {"lat0": float(south), "lon0": float(west), "dlat": ICON_STEP,
                "dlon": ICON_STEP, "rows": n, "cols": n}
        return [(layer, units, scale, grid, cubes[layer][:, r0:r0 + n, c0:c0 + n])
                for layer, (units, scale) in ICON_LAYERS.items()]

    todo = [t for t in icon_tiles(sea) if not only or t[0] in only]
    write_tiles(out_dir, provider.key, provider.key + "-world", provider.model,
                run_iso, hours, todo, cut, provider.credits, ICON_NOTES, t0)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out_dir")
    p.add_argument("--model", default="gfs", choices=("gfs", "ecmwf", "icon-eu"))
    p.add_argument("--run", help="model run, e.g. 2026-12-07T12 (default: newest complete)")
    p.add_argument("--hours", type=int, default=120)
    p.add_argument("--keep-online", metavar="URL")
    p.add_argument("--only", help="comma-separated tile names, for tests")
    a = p.parse_args()
    only = set(a.only.split(",")) if a.only else None
    if a.model == "icon-eu":
        built = build_icon(a.out_dir, a.run, a.hours, a.keep_online, only)
    else:
        built = build(a.out_dir, a.run, a.hours, a.keep_online, only, a.model)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            # "world_built" for GFS (as before), "ecmwf_world_built" for
            # ECMWF, "icon_eu_world_built" for ICON-EU.
            name = "world_built" if a.model == "gfs" else a.model.replace("-", "_") + "_world_built"
            f.write("%s=%s\n" % (name, "true" if built else "false"))
