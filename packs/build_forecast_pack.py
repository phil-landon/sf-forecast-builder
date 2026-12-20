"""Build a regional forecast pack: wind, gusts and waves for one area.

Plain English: weather centres run computer forecasts a few times a day and
publish the results as big files covering the whole world (GRIB2 format).
This tool takes the newest complete forecast run, keeps only the few numbers
that matter to the router (wind, gusts and waves) for a small box around the
sailing area, and packs them into one small file the app can download before
it leaves the dock. After that the app needs no signal to route.

Models (providers). Each one is a small class below, so others can be
added without touching the app's routing code. Each
model gets its own pack; the app keeps them side by side and picks, for
every place and time, the finest one that covers it:
  * gfs: NOAA GFS (wind and gusts, 0.25 degree grid, about 25 km) and
    GFS-Wave (waves, global 0.16 degree grid, about 15 km).
    Read from NOAA's free copy on Amazon S3 (noaa-gfs-bdp-pds), not the
    NOMADS server, which rate-limits. No account needed.
    Credit: "NOAA National Weather Service (GFS, GFS-Wave)". We must not say
    or imply that NOAA endorses the product.
  * arome: Meteo-France AROME (wind and gusts, 0.01 degree grid, about
    1.3 km, kept at every 2nd square, see Arome.strides; no waves). Fine enough to show sea breezes and the wind
    bending round headlands and the Isle of Wight, which GFS's 25 km squares
    smooth away. New run every 3 hours, about 2 days ahead, so the app uses
    it for the near term and GFS beyond. Free under the French "Licence
    Ouverte 2.0" (commercial use allowed, credit required), read from
    Meteo-France's open data on files.data.gouv.fr. No account needed.
    Credit: "Meteo-France, AROME model (Licence Ouverte 2.0)".
  * ecmwf: ECMWF IFS open data (wind, gusts and waves, 0.25 degree grid,
    about 25 km, every 3 hours out to 5 days). Same grid size as GFS but
    usually the more accurate model, so the app uses it before GFS (and
    after AROME). Its waves come from ECMWF's own wave model on the same
    grid. Free under CC BY 4.0 since October 2025 (commercial use allowed,
    credit required, and we must say we changed the data: we cut it to a
    box and round it). Read from ECMWF's open data copy on Google Cloud
    (see Ecmwf.base); each file has a JSON ".index" listing where each
    field starts. Only the 00 and 12 UTC runs are used, to keep GitHub
    minutes down.
    Credit: see Ecmwf.credits.

  * icon-eu: DWD ICON-EU (wind and gusts, about 6.5 km, over Europe;
    no waves). Between AROME (1.3 km, 2 days) and ECMWF (25 km) in detail,
    out to 5 days. DWD publishes it on the model's own grid of triangles
    only, so each field is moved to a regular 0.0625 degree grid (29.5 to
    70.5 N, 23.5 W to 62.5 E; see Regridder) using the cell positions
    (CLAT, CLON) that come with each run. Free under CC BY 4.0 (commercial
    use allowed, credit required, changes noted). Each field is one
    whole-Europe file (about 1 MB), downloaded whole and, with
    ICON_EU_CACHE set, kept for build_world_tiles.py to reuse. Read from
    DWD's open data server, or the Source Cooperative archive if DWD has no
    complete run. 00 and 12 UTC runs only.
    Credit: see ICON_EU_CREDITS.

How it fetches only what it needs: every GFS file has a small ".idx" index
listing where each field starts, so we download just those byte ranges
(about 1 MB per hour of forecast) instead of the whole 500 MB file.
AROME files have no index, so we read the first few hundred bytes of each
field to see what it is and where the next one starts, then download only
the wind and gust fields.

Safety choices:
  * Waves: the wave model's coastline is coarse (15 km squares), so the
    Solent and the harbours count as land and have no wave value. Squares
    with no value take the value of the nearest open-sea square within
    WAVE_FILL_CELLS. That is cautious: sheltered water will usually show
    bigger waves than it really has. Further from the sea they stay unknown.
  * Nothing is invented: if a field is missing for an hour, that hour is
    left as "missing" in the pack and the app treats it as unknown.

Output format (.sfwx, little-endian):
  magic  "SFWX"
  uint16 format version (1)
  uint32 length of the JSON header in bytes
  JSON header (UTF-8): model, run time, created time, area, forecast hours,
         credits, and for each layer its name, units, scale, grid and where
         its data starts.
  then for each layer: int16 values, [hour][row][column], south row first,
         west column first. value * scale = real value. -32768 = missing.
  Version 2 is the same, except a layer may say "encoding": "delta": then
  each row holds its first value followed by the change from one square to
  the next (west to east), which compresses far better for fine grids such
  as AROME's. A missing square is stored as -32768 and does not count as
  the "previous" value. Old app versions only read version 1, so only
  packs for new models use version 2.

Usage:
  python3 build_forecast_pack.py OUT.sfwx [--area solent] [--model gfs]
         [--run 2026-12-06T12] [--hours 120] [--keep-online URL]
  --keep-online: if the site at URL already has this run, copy its files
  instead of building (so a publish keeps every model's files online).
Needs: pip install eccodes eccodeslib numpy
"""

import argparse
import gzip
import datetime as dt
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import eccodes
import numpy as np

MISSING = -32768
WAVE_FILL_CELLS = 2

# Areas: south, north, west, east (degrees). Each box is the chart pack's
# area plus a margin, so every point the router can visit has forecast grid
# points all round it.
AREAS = {
    "solent": {
        "name": "Weymouth to Selsey Bill",
        "box": (49.75, 51.25, -3.5, 0.5),
        # Fine models only need a small margin round the area pack
        # (50.40-50.95 N, 2.6-0.6 W): their squares are about 1 km.
        "detail_box": (50.35, 51.0, -2.7, -0.5),
    },
}


def forecast_hours(max_hours):
    """Hourly for the first 72 hours, then every 3 hours."""
    return [h for h in range(0, max_hours + 1) if h <= 72 or h % 3 == 0]


def fetch(url, byte_range=None, tries=4):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "forecast-builder/0.1"})
            if byte_range:
                req.add_header("Range", "bytes=%d-%s" % (byte_range[0], "" if byte_range[1] is None else byte_range[1]))
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code == 416:  # asked for bytes past the end of the file
                return b""
            err = e
        except Exception as e:  # network blip: wait and try again
            err = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("Could not download %s: %s" % (url, err))


def exists(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "forecast-builder/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=30):
            return True
    except urllib.error.HTTPError:
        return False


def read_idx(text):
    """Turn a GRIB .idx file into [(start_byte, end_byte_or_None, 'VAR:level')]."""
    rows = [line.split(":") for line in text.strip().splitlines()]
    out = []
    for i, r in enumerate(rows):
        start = int(r[1])
        end = int(rows[i + 1][1]) - 1 if i + 1 < len(rows) else None
        out.append((start, end, r[3] + ":" + r[4]))
    return out


def decode(grib_bytes, box):
    """Decode one GRIB2 field and cut out the box.

    Returns (values[rows][cols] south row first, NaN for missing; grid)."""
    gid = eccodes.codes_new_from_message(grib_bytes)
    try:
        eccodes.codes_set(gid, "missingValue", 1e20)
        ni = eccodes.codes_get(gid, "Ni")
        nj = eccodes.codes_get(gid, "Nj")
        vals = eccodes.codes_get_values(gid).reshape(nj, ni)
        lat1 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
        lat2 = eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees")
        lon1 = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
        lon2 = eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees")
    finally:
        eccodes.codes_release(gid)
    lats = np.linspace(lat1, lat2, nj)
    if lon2 < lon1:
        lon2 += 360
    lons = np.linspace(lon1, lon2, ni)
    if lat1 > lat2:  # file runs north to south: flip so south comes first
        lats, vals = lats[::-1], vals[::-1]
    vals = np.where(vals > 1e19, np.nan, vals)
    lons = np.where(lons > 180, lons - 360, lons)
    order = np.argsort(lons)
    lons, vals = lons[order], vals[:, order]
    south, north, west, east = box
    r = np.where((lats >= south - 1e-6) & (lats <= north + 1e-6))[0]
    c = np.where((lons >= west - 1e-6) & (lons <= east + 1e-6))[0]
    cut = vals[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    grid = {
        "lat0": round(float(lats[r[0]]), 6),
        "lon0": round(float(lons[c[0]]), 6),
        "dlat": round(float(lats[r[1]] - lats[r[0]]), 6),
        "dlon": round(float(lons[c[1]] - lons[c[0]]), 6),
        "rows": int(cut.shape[0]),
        "cols": int(cut.shape[1]),
    }
    return cut, grid


def fill_from_nearest(grid_vals, max_cells):
    """Give missing squares the value of the nearest square with data."""
    out = grid_vals.copy()
    missing = np.isnan(out)
    if not missing.any() or missing.all():
        return out
    rows, cols = out.shape
    have = np.argwhere(~missing)
    for r, c in np.argwhere(missing):
        d = np.max(np.abs(have - (r, c)), axis=1)
        best = d.min()
        if best <= max_cells:
            nearest = have[d == best]
            out[r, c] = np.mean([grid_vals[a, b] for a, b in nearest])
    return out


class Gfs:
    """NOAA GFS winds and GFS-Wave waves, from the AWS open data copy."""

    key = "gfs"
    model = "GFS"
    bucket = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
    credits = [
        "Wind and wave forecasts: NOAA National Weather Service, GFS and "
        "GFS-Wave models (via NOAA Open Data Dissemination on AWS). NOAA does "
        "not endorse this product.",
    ]
    # Layer name -> (file kind, GRIB "VAR:level", units, scale)
    layers = {
        "wind_u": ("atmos", "UGRD:10 m above ground", "m/s", 0.01),
        "wind_v": ("atmos", "VGRD:10 m above ground", "m/s", 0.01),
        "gust": ("atmos", "GUST:surface", "m/s", 0.01),
        "wave_height": ("wave", "HTSGW:surface", "m", 0.01),
        "wave_period": ("wave", "PERPW:surface", "s", 0.01),
        "wave_from": ("wave", "DIRPW:surface", "deg", 0.1),
    }

    out_layers = {name: (units, scale) for name, (_, _, units, scale) in layers.items()}
    strides = {}
    detail = False
    encoding = "plain"

    def hours(self, max_hours):
        return forecast_hours(max_hours)

    def url(self, run, kind, hour):
        d, h = run.strftime("%Y%m%d"), run.strftime("%H")
        if kind == "atmos":
            return "%s/gfs.%s/%s/atmos/gfs.t%sz.pgrb2.0p25.f%03d" % (self.bucket, d, h, h, hour)
        return "%s/gfs.%s/%s/wave/gridded/gfswave.t%sz.global.0p16.f%03d.grib2" % (self.bucket, d, h, h, hour)

    def latest_run(self, last_hour):
        """Newest run whose last needed hour is already published."""
        now = dt.datetime.now(dt.timezone.utc)
        run = now.replace(minute=0, second=0, microsecond=0, hour=now.hour // 6 * 6)
        for _ in range(8):  # look back up to two days
            if all(exists(self.url(run, k, last_hour) + ".idx") for k in ("atmos", "wave")):
                return run
            run -= dt.timedelta(hours=6)
        raise RuntimeError("No complete GFS run found in the last two days.")

    def fields_for_hour(self, run, hour, box):
        """Download and cut every layer for one forecast hour."""
        out = {}
        for kind in ("atmos", "wave"):
            url = self.url(run, kind, hour)
            idx = fetch(url + ".idx")
            if idx is None:
                continue
            entries = {name: (a, b) for a, b, name in read_idx(idx.decode())}
            for layer, (k, var, _, _) in self.layers.items():
                if k != kind or var not in entries:
                    continue
                data = fetch(url, entries[var])
                out[layer] = decode(data, box)
        return out


def grib_fields(url, wanted, tries=4):
    """Walk the GRIB2 messages of a file with no index, reading only each
    message's first bytes, and return {name: (start, end)} for the fields in
    `wanted` ({name: (discipline, category, number, level type, level)}).
    Returns None if the file does not exist."""
    out, offset = {}, 0
    while len(out) < len(wanted):
        head = fetch(url, (offset, offset + 2047), tries)
        if head is None and offset == 0:
            return None
        if not head or len(head) < 16 or head[:4] != b"GRIB":
            break
        discipline = head[6]
        total = struct.unpack(">Q", head[8:16])[0]
        # Sections 1 to 4 follow, each starting with its length and number.
        pos, product = 16, None
        while product is None and pos < total:
            if pos + 28 > len(head):  # need more of the message's start
                more = fetch(url, (offset + len(head), offset + pos + 2047), tries)
                if not more:
                    break
                head += more
                continue
            length, number = struct.unpack(">IB", head[pos:pos + 5])
            if number == 4:
                sec = head[pos:pos + 28]
                category, param = sec[9], sec[10]
                surface, scale = sec[22], struct.unpack(">b", sec[23:24])[0]
                value = struct.unpack(">I", sec[24:28])[0] / 10.0 ** scale
                product = (discipline, category, param, surface, round(value, 3))
            elif length < 5:
                break
            pos += length
        for name, key in wanted.items():
            if product == key and name not in out:
                out[name] = (offset, offset + total - 1)
        if os.environ.get("FORECAST_GRIB_LIST"):
            print("    %s @%d %d bytes: %s" % (url.rsplit("/", 1)[-1], offset, total, product))
        offset += total
    return out


class Arome:
    """Meteo-France AROME 0.01 degree (about 1.3 km) wind and gusts."""

    key = "arome"
    model = "AROME"
    base = "https://files.data.gouv.fr/meteofrance-pnt/pnt"
    detail = True  # cut to the small "detail_box"
    encoding = "delta"
    credits = [
        "Fine-scale wind forecasts: Meteo-France, AROME model (data from "
        "meteo.data.gouv.fr, Licence Ouverte / Open Licence 2.0).",
    ]
    # Layer name -> (discipline, category, number, surface, level).
    # WMO codes: 2/2 and 2/3 are the east and north wind, 2/23 and 2/24 the
    # east and north gust, 2/22 the gust speed; 103 = metres above ground.
    layers = {
        "wind_u": (0, 2, 2, 103, 10),
        "wind_v": (0, 2, 3, 103, 10),
        "gust_u": (0, 2, 23, 103, 10),
        "gust_v": (0, 2, 24, 103, 10),
        "gust": (0, 2, 22, 103, 10),
    }
    # Surface packages to look in, in order (SP1 holds the 10 m wind).
    packages = ("SP1", "HP1")
    # The gust's east and north parts become one "gust" layer (its speed).
    # Stored to 0.2 m/s (0.4 kn), far finer than routing needs.
    out_layers = {
        "wind_u": ("m/s", 0.2),
        "wind_v": ("m/s", 0.2),
        "gust": ("m/s", 0.2),
    }
    # Keep every 2nd square (0.02 degrees: about 2.2 km north-south, 1.4 km
    # east-west) and every 4th for gusts. Like every weather model, AROME
    # only really resolves features several squares across (5 km or more),
    # so this loses no real detail and makes packs about a quarter of the
    # size (measured on real runs, December 2026: about 3 KB per forecast
    # time instead of 13 KB). The app blends between squares.
    strides = {"wind_u": 2, "wind_v": 2, "gust": 4}
    # Every 3 hours AROME starts a new run; we publish the 00, 06, 12 and
    # 18 UTC ones, which keeps the GitHub minutes used in check and is plenty
    # for planning a day's sail.
    run_every = 6

    def hours(self, max_hours):
        return list(range(0, max_hours + 1))

    def url(self, run, package, hour):
        r = run.strftime("%Y-%m-%dT%H:00:00Z")
        return "%s/%s/arome/001/%s/arome__001__%s__%02dH__%s.grib2" % (
            self.base, r, package, package, hour, r)

    def latest_run(self, last_hour):
        """Newest run with the needed hours published. Some runs stop
        sooner than others, so a run counts as ready once hour 36 (or
        last_hour if smaller) is out; later hours are taken if present."""
        need = min(last_hour, 36)
        now = dt.datetime.now(dt.timezone.utc)
        run = now.replace(minute=0, second=0, microsecond=0,
                          hour=now.hour // self.run_every * self.run_every)
        for _ in range(8):
            if fetch(self.url(run, "SP1", need), (0, 15)) is not None:
                return run
            run -= dt.timedelta(hours=self.run_every)
        raise RuntimeError("No complete AROME run found in the last two days.")

    def fields_for_hour(self, run, hour, box):
        out = {}
        for package in self.packages:
            wanted = {k: v for k, v in self.layers.items() if k not in out}
            if "gust" in out or ("gust_u" in out and "gust_v" in out):
                for k in ("gust", "gust_u", "gust_v"):
                    wanted.pop(k, None)
            if not wanted or (package != self.packages[0] and "wind_u" in out):
                break  # only look further for the wind itself, not gusts
            url = self.url(run, package, hour)
            found = grib_fields(url, wanted)
            if not found:
                continue
            for layer, rng in found.items():
                out[layer] = decode(fetch(url, rng), box)
            if "wind_u" in out and "wind_v" in out and (
                    "gust" in out or ("gust_u" in out and "gust_v" in out)):
                break
        # One gust speed from its two parts, if the file gives parts.
        if "gust_u" in out and "gust_v" in out:
            (gu, grid), (gv, _) = out.pop("gust_u"), out.pop("gust_v")
            out["gust"] = (np.hypot(gu, gv), grid)
        out.pop("gust_u", None)
        out.pop("gust_v", None)
        return out


def read_ecmwf_index(text):
    """Turn an ECMWF open data .index file (one JSON object per line) into
    {param: (start_byte, end_byte)} for the single-level fields."""
    out = {}
    for line in text.strip().splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("levtype") != "sfc" or "param" not in e:
            continue
        start, length = int(e["_offset"]), int(e["_length"])
        out[e["param"]] = (start, start + length - 1)
    return out


# ECMWF names some fields differently further ahead: the gust is "10fg"
# up to 90 hours and "10fg3" (strongest in the last 3 hours) after that.
ECMWF_ALTERNATIVES = {"10fg": ("10fg", "10fg3")}


def ecmwf_param(param, entries):
    """The name `param` has in this file's index, or None if it has none."""
    for name in ECMWF_ALTERNATIVES.get(param, (param,)):
        if name in entries:
            return name
    return None


ECMWF_BASE = os.environ.get(
    "ECMWF_OPEN_DATA_URL", "https://storage.googleapis.com/ecmwf-open-data")

ECMWF_CREDITS = [
    "Wind and wave forecasts: ECMWF open data, IFS model. Copyright "
    "European Centre for Medium-Range Weather Forecasts (ECMWF), licensed "
    "under CC BY 4.0. The data has been cut to small areas and rounded. "
    "ECMWF accepts no liability for errors or omissions in the data.",
]


class Ecmwf:
    """ECMWF IFS 0.25 degree open data: wind, gusts and waves."""

    key = "ecmwf"
    model = "ECMWF"
    # ECMWF's own server (data.ecmwf.int) limits how many downloads can run
    # at once; the Google Cloud copy holds the same files and doesn't.
    base = ECMWF_BASE
    detail = False
    encoding = "plain"
    credits = ECMWF_CREDITS
    # Layer name -> (stream, ECMWF short name, units, scale)
    layers = {
        "wind_u": ("oper", "10u", "m/s", 0.01),
        "wind_v": ("oper", "10v", "m/s", 0.01),
        # Strongest gust: "10fg" (since the last output, up to 90 hours
        # ahead) or "10fg3" (in the last 3 hours, after that). None at the
        # run's first hour. See ecmwf_param().
        "gust": ("oper", "10fg", "m/s", 0.01),
        "wave_height": ("wave", "swh", "m", 0.01),
        "wave_period": ("wave", "pp1d", "s", 0.01),  # peak period, as GFS
        "wave_from": ("wave", "mwd", "deg", 0.1),  # mean direction
    }
    out_layers = {name: (units, scale) for name, (_, _, units, scale) in layers.items()}
    strides = {}
    run_every = 12  # 00 and 12 UTC only (GitHub minutes)

    def hours(self, max_hours):
        return list(range(0, max_hours + 1, 3))

    def url(self, run, stream, hour):
        d, h = run.strftime("%Y%m%d"), run.strftime("%H")
        return "%s/%s/%sz/ifs/0p25/%s/%s%s0000-%dh-%s-fc.grib2" % (
            self.base, d, h, stream, d, h, hour, stream)

    def index_url(self, run, stream, hour):
        return self.url(run, stream, hour)[:-len(".grib2")] + ".index"

    def latest_run(self, last_hour):
        now = dt.datetime.now(dt.timezone.utc)
        run = now.replace(minute=0, second=0, microsecond=0,
                          hour=now.hour // self.run_every * self.run_every)
        for _ in range(48 // self.run_every):  # look back up to two days
            if all(exists(self.index_url(run, s, last_hour)) for s in ("oper", "wave")):
                return run
            run -= dt.timedelta(hours=self.run_every)
        raise RuntimeError("No complete ECMWF run found in the last two days.")

    def fields_for_hour(self, run, hour, box):
        out = {}
        for stream in ("oper", "wave"):
            idx = fetch(self.index_url(run, stream, hour))
            if idx is None:
                continue
            entries = read_ecmwf_index(idx.decode())
            for layer, (st, param, _, _) in self.layers.items():
                param = ecmwf_param(param, entries)
                if st != stream or param is None:
                    continue
                if layer == "gust" and hour == 0:
                    continue  # a "gust in the last 3 hours" at the start is 0
                out[layer] = decode(fetch(self.url(run, stream, hour), entries[param]), box)
        return out


# DWD ICON-EU. Since early December 2026 DWD publishes it only on the
# model's own ("icosahedral") grid of triangles, in a new folder layout:
#   <base>/p/<FIELD>/r/<YYYY-MM-DDTHH:00>/s/PT<HHH>H00M.grib2
# DWD's server is tried first; the Source Cooperative archive (an exact
# copy, updated a few times a day) is the fallback, and lets the tool be
# tested from places that can't reach DWD (a sandboxed development machine). Its
# layout is <mirror>/<YYYY-MM-DDTHH>/<FIELD>/PT<HHH>H00M.grib2.
ICON_EU_BASE = os.environ.get(
    "ICON_EU_URL", "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu")
ICON_EU_MIRROR = os.environ.get(
    "ICON_EU_MIRROR_URL",
    "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/"
    "dynamical/dwd-icon-grib/icon-eu/icosahedral")

ICON_EU_CREDITS = [
    "Fine-scale wind forecasts: Deutscher Wetterdienst (DWD), ICON-EU "
    "model, licensed under CC BY 4.0. The data has been moved to a "
    "regular grid, cut to small areas and rounded.",
]


def fetch_cached(url, cache=None):
    """A whole file, or None if missing. With [cache] (a folder), each file
    is downloaded only once, so the area pack and the tiles can share one
    download."""
    import hashlib
    path = None
    if cache:
        os.makedirs(cache, exist_ok=True)
        path = os.path.join(cache, hashlib.sha1(url.encode()).hexdigest()[:20]
                            + ".grib2")
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()
    raw = fetch(url)
    if raw is None:
        return None
    if path:
        with open(path + ".part", "wb") as f:
            f.write(raw)
        os.replace(path + ".part", path)
    return raw


def decode_unstructured(grib_bytes):
    """(values, grid id) of one field on ICON's own grid, NaN = none."""
    gid = eccodes.codes_new_from_message(grib_bytes)
    try:
        eccodes.codes_set(gid, "missingValue", 1e20)
        vals = eccodes.codes_get_values(gid)
        try:
            uuid = eccodes.codes_get(gid, "uuidOfHGrid")
        except Exception:  # noqa: BLE001 (older files: no id)
            uuid = None
    finally:
        eccodes.codes_release(gid)
    return np.where(vals > 1e19, np.nan, vals), uuid


class Regridder:
    """Moves values from ICON's triangle cells onto a regular latitude and
    longitude grid: each regular point takes the inverse-distance-weighted
    mean of the 4 nearest cell centres (about 6.5 km apart). Points further
    than [reach_km] from any cell (outside the model's area) get no value.
    Worked out once per grid and reused for every field."""

    def __init__(self, clat, clon, domain, step, reach_km=10.0, k=4):
        from scipy.spatial import cKDTree
        s0, n0, w0, e0 = domain
        self.lats = np.round(np.arange(s0, n0 + step / 2, step), 6)
        self.lons = np.round(np.arange(w0, e0 + step / 2, step), 6)
        self.shape = (len(self.lats), len(self.lons))
        tree = cKDTree(_xyz(clat, clon))
        la, lo = np.meshgrid(self.lats, self.lons, indexing="ij")
        d, i = tree.query(_xyz(la.ravel(), lo.ravel()), k=k)
        d = d * 6371.0  # chord on the unit sphere -> km (close enough)
        w = 1.0 / np.maximum(d, 0.01) ** 2
        w[d > reach_km * 2] = 0  # far cells don't count
        self.idx, self.w = i, w
        self.inside = d[:, 0] <= reach_km
        self.step = step

    def apply(self, vals):
        """[vals] on ICON's cells -> regular grid, south row first."""
        v = vals[self.idx]
        ok = ~np.isnan(v) & (self.w > 0)
        w = np.where(ok, self.w, 0)
        tot = w.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = (np.nan_to_num(v) * w).sum(axis=1) / tot
        out[(tot == 0) | ~self.inside] = np.nan
        return out.reshape(self.shape)

    def cut(self, grid_vals, box):
        """(values cut to [box], grid) in the same form as decode()."""
        south, north, west, east = box
        r = np.where((self.lats >= south - 1e-6) & (self.lats <= north + 1e-6))[0]
        c = np.where((self.lons >= west - 1e-6) & (self.lons <= east + 1e-6))[0]
        cut = grid_vals[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
        return cut, {
            "lat0": round(float(self.lats[r[0]]), 6),
            "lon0": round(float(self.lons[c[0]]), 6),
            "dlat": self.step, "dlon": self.step,
            "rows": int(cut.shape[0]), "cols": int(cut.shape[1]),
        }


def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                            np.sin(la)])


class IconEu:
    """DWD ICON-EU (about 7 km): wind and gusts over Europe."""

    key = "icon-eu"
    model = "ICON-EU"
    detail = False  # the whole area box: 7 km squares need a wider margin
    encoding = "delta"
    credits = ICON_EU_CREDITS
    # Layer name -> DWD field. VMAX_10M is the strongest gust since the
    # previous forecast time.
    layers = {"wind_u": "U_10M", "wind_v": "V_10M", "gust": "VMAX_10M"}
    # Stored to 0.1 m/s (0.2 kn), as the worldwide tiles.
    out_layers = {"wind_u": ("m/s", 0.1), "wind_v": ("m/s", 0.1),
                  "gust": ("m/s", 0.1)}
    strides = {}
    # ICON-EU runs every 3 hours; the 00, 06, 12 and 18 UTC runs go to 120
    # hours (the others stop at 30), so those four are used.
    run_every = 6
    # The regular grid we move it to (south, north, west, east) and its
    # step, degrees: the same as DWD's old regular files.
    domain = (29.5, 70.5, -23.5, 62.5)
    step = 0.0625

    def __init__(self, base=None, mirror=None, cache=None, step=None):
        self.bases = [b for b in (base or ICON_EU_BASE,
                                  mirror or ICON_EU_MIRROR) if b]
        self.base = self.bases[0]
        self.cache = cache or os.environ.get("ICON_EU_CACHE")
        self.grid_step = step or self.step
        self._regrid = None
        self._lock = None

    def hours(self, max_hours):
        return forecast_hours(max_hours)

    @staticmethod
    def _dwd(base):
        return "dwd.de" in base

    def field_url(self, run, field, hour, base=None):
        base = base or self.base
        s = "PT%03dH00M.grib2" % hour
        if self._dwd(base):
            return "%s/p/%s/r/%s%%3A00/s/%s" % (base, field, run.strftime("%Y-%m-%dT%H"), s)
        return "%s/%s/%s/%s" % (base, run.strftime("%Y-%m-%dT%H"), field, s)

    def url(self, run, layer, hour, base=None):
        return self.field_url(run, self.layers[layer], hour, base)

    def land_url(self, run):
        return self.field_url(run, "FR_LAND", 0)

    def latest_run(self, last_hour):
        """Newest run with its last needed hour out, trying DWD first and
        then the archive."""
        now = dt.datetime.now(dt.timezone.utc)
        newest = now.replace(minute=0, second=0, microsecond=0,
                             hour=now.hour // self.run_every * self.run_every)
        for base in self.bases:
            run = newest
            for _ in range(48 // self.run_every):
                if exists(self.url(run, "wind_v", last_hour, base)):
                    self.base = base
                    if base != self.bases[0]:
                        print("ICON-EU: DWD has no complete run; using the archive")
                    return run
                run -= dt.timedelta(hours=self.run_every)
            print("  ICON-EU: nothing at", self.url(newest, "wind_v", last_hour, base))
        raise RuntimeError("No complete ICON-EU run found in the last two days.")

    def regridder(self, run):
        """The Regridder for this run's grid (from its CLAT and CLON)."""
        import threading
        if self._lock is None:
            self._lock = threading.Lock()
        with self._lock:
            if self._regrid is None:
                clat = fetch_cached(self.field_url(run, "CLAT", 0), self.cache)
                clon = fetch_cached(self.field_url(run, "CLON", 0), self.cache)
                if clat is None or clon is None:
                    raise RuntimeError("ICON-EU cell positions (CLAT, CLON) missing")
                (la, uid), (lo, _) = decode_unstructured(clat), decode_unstructured(clon)
                self._regrid = Regridder(la, lo, self.domain, self.grid_step)
                self._regrid.uuid = uid
        return self._regrid

    def regular(self, run, data):
        """One downloaded field on the regular grid."""
        rg = self.regridder(run)
        vals, uid = decode_unstructured(data)
        if uid is not None and rg.uuid is not None and uid != rg.uuid:
            raise RuntimeError("ICON-EU field on a different grid from CLAT/CLON")
        return rg.apply(vals)

    def grids_for_hour(self, run, hour, box):
        """{layer: (values, grid)} cut to [box] for one forecast hour."""
        out = {}
        for layer in self.layers:
            if layer == "gust" and hour == 0:
                continue  # "strongest gust since the last time" means nothing yet
            data = fetch_cached(self.url(run, layer, hour), self.cache)
            if data is not None:
                out[layer] = self.regridder(run).cut(self.regular(run, data), box)
        return out

    def fields_for_hour(self, run, hour, box):
        return self.grids_for_hour(run, hour, box)


PROVIDERS = {"gfs": Gfs, "arome": Arome, "ecmwf": Ecmwf, "icon-eu": IconEu}


def build(out_path, area_key, model_key, run_text, max_hours, keep_online=None,
          compare=False):
    area = AREAS[area_key]
    provider = PROVIDERS[model_key]()
    box = area["detail_box"] if provider.detail else area["box"]
    hours = provider.hours(max_hours)
    if run_text:
        run = dt.datetime.strptime(run_text, "%Y-%m-%dT%H").replace(tzinfo=dt.timezone.utc)
    else:
        run = provider.latest_run(hours[-1])
    run_iso = run.strftime("%Y-%m-%dT%H:%M:%SZ")
    if keep_online and copy_online(keep_online, area_key, out_path, run_iso):
        return False
    print("Using %s run %s, up to %d forecast times" % (provider.model, run.strftime("%Y-%m-%d %HZ"), len(hours)))

    with ThreadPoolExecutor(max_workers=8) as pool:
        per_hour = list(pool.map(lambda h: provider.fields_for_hour(run, h, box), hours))
    # Runs that stop short just end sooner: drop hours with no data at all.
    while hours and not per_hour[-1]:
        hours, per_hour = hours[:-1], per_hour[:-1]
    if not hours:
        raise RuntimeError("No data found for %s run %s" % (provider.model, run_iso))

    stacks = []  # (layer, units, scale, grid, array[hour][row][col])
    for layer, (units, scale) in provider.out_layers.items():
        grid = next((f[layer][1] for f in per_hour if layer in f), None)
        if grid is None:
            print("  %s: no data in this run, left out" % layer)
            continue
        stride = provider.strides.get(layer, 1)
        kept = dict(grid, rows=(grid["rows"] + stride - 1) // stride,
                    cols=(grid["cols"] + stride - 1) // stride,
                    dlat=round(grid["dlat"] * stride, 6), dlon=round(grid["dlon"] * stride, 6))
        stack = np.full((len(hours), kept["rows"], kept["cols"]), MISSING, dtype="<i2")
        for t, fields in enumerate(per_hour):
            if layer not in fields:
                continue
            vals, g = fields[layer]
            if g != grid:
                raise RuntimeError("Grid changed between hours for " + layer)
            vals = vals[::stride, ::stride]
            if layer.startswith("wave"):
                vals = fill_from_nearest(vals, WAVE_FILL_CELLS)
            packed = np.round(vals / scale)
            packed = np.where(np.isnan(packed), MISSING, np.clip(packed, -32767, 32767))
            stack[t] = packed.astype("<i2")
        stacks.append((layer, units, scale, kept, stack))
        missing_hours = sum(1 for f in per_hour if layer not in f)
        print("  %s: %dx%d grid, %d hours missing" % (layer, kept["rows"], kept["cols"], missing_hours))

    header = {
        "provider": provider.key,
        "model": provider.model,
        "run": run_iso,
        "created": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "area": {"key": area_key, "name": area["name"], "south": box[0], "north": box[1],
                 "west": box[2], "east": box[3]},
        "hours": hours,
        "credits": provider.credits,
        "notes": (["Waves in sheltered water are taken from the nearest open-sea "
                   "square of the wave model, so they are often overstated."]
                  if any(st[0].startswith("wave") for st in stacks) else []),
    }
    enc = provider.encoding

    if compare:  # how big would the packs be with other choices?
        keep = trimmed_indices(hours, 24, 1)
        for e in ("plain", "delta"):
            n = len(gzip.compress(pack_bytes(header, stacks, keep, e), 9, mtime=0))
            print("  Size check, %s: %.1f KB per forecast time" % (e, n / 1024 / len(keep)))

    full = pack_bytes(header, stacks, list(range(len(hours))), enc)
    with open(out_path, "wb") as f:
        f.write(full)
    print("Wrote %s (%.0f KB)" % (out_path, len(full) / 1024))

    # Smaller, compressed packs for phones on metered connections: the first
    # N hours at steps of 1, 3 or 6 hours. The app
    # asks for <model>.h<N>.s<step>.sfwx.gz and falls back to the full pack.
    # A model that stops sooner (AROME, about 2 days) still gets the longer
    # names, holding all it has, so the app can ask every model the same way.
    trimmed = {}
    base = out_path[:-len(".sfwx")] if out_path.endswith(".sfwx") else out_path
    for i, max_h in enumerate(TRIM_HOURS):
        if i > 0 and TRIM_HOURS[i - 1] >= hours[-1]:
            continue  # same as the shorter one
        for step in TRIM_STEPS:
            keep = trimmed_indices(hours, max_h, step)
            data = gzip.compress(pack_bytes(header, stacks, keep, enc), compresslevel=9, mtime=0)
            name = "%s.h%d.s%d.sfwx.gz" % (base, max_h, step)
            with open(name, "wb") as f:
                f.write(data)
            trimmed[os.path.basename(name)] = len(data)
    for name, size in sorted(trimmed.items(), key=lambda kv: kv[1]):
        print("  %s: %.0f KB" % (name, size / 1024))

    # The tiny "what's new" file the app reads first, so it can skip the
    # download when it already has this run.
    meta = dict(header)
    meta["bytes"] = len(full)
    meta["trimmed"] = trimmed
    with open(out_path + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    return True


def copy_online(site, area_key, out_path, run_iso=None):
    """If `site` already has this run of this pack (any run if run_iso is
    None), copy its files next to out_path and return True. The publish step uploads a whole new site, so
    a model with no new run must still have its files in it."""
    name = os.path.basename(out_path)
    url = "%s/%s/%s" % (site.rstrip("/"), area_key, name)
    try:
        raw = fetch(url + ".json", tries=2)
        meta = json.loads(raw) if raw else None
    except Exception:
        meta = None
    if not meta or (run_iso is not None and meta.get("run") != run_iso):
        return False
    folder = os.path.dirname(out_path) or "."
    for f in [name] + sorted(meta.get("trimmed", {})):
        data = fetch("%s/%s/%s" % (site.rstrip("/"), area_key, f), tries=3)
        if data is None:
            return False  # something is missing online: build it afresh
        with open(os.path.join(folder, f), "wb") as out:
            out.write(data)
    with open(out_path + ".json", "wb") as out:
        out.write(raw)
    print("%s run %s is already online: kept its files" % (meta.get("model", name), run_iso))
    return True


TRIM_HOURS = (24, 48, 72, 120)
TRIM_STEPS = (1, 3, 6)


def trimmed_indices(hours, max_hours, step):
    """Which forecast times a trimmed pack keeps: up to max_hours ahead, on
    whole multiples of step. Readers that ask for trimmed packs must use
    the same rule."""
    return [i for i, h in enumerate(hours) if h <= max_hours and h % step == 0]


def delta_rows(stack):
    """Store each row as its first value then square-to-square changes,
    skipping missing squares (see "Version 2" at the top)."""
    out = stack.astype(np.int32).copy()
    prev = np.zeros(stack.shape[:-1], dtype=np.int32)
    have_prev = np.zeros(stack.shape[:-1], dtype=bool)
    for c in range(stack.shape[-1]):
        col = stack[..., c].astype(np.int32)
        ok = col != MISSING
        d = np.where(have_prev, col - prev, col)
        out[..., c] = np.where(ok, d, MISSING)
        prev = np.where(ok, col, prev)
        have_prev |= ok
    if (out[out != MISSING] <= MISSING).any() or out.max() > 32767:
        raise RuntimeError("Change between squares too big for delta encoding")
    return out.astype("<i2")


def pack_bytes(header, stacks, keep, encoding="plain"):
    """The .sfwx file holding only the forecast times at indices `keep`."""
    layers, blobs, offset = [], [], 0
    for layer, units, scale, grid, stack in stacks:
        part = np.ascontiguousarray(stack[keep])
        if encoding == "delta":
            part = delta_rows(part)
        blob = part.tobytes()
        entry = {"name": layer, "units": units, "scale": scale, "grid": grid,
                 "offset": offset, "bytes": len(blob)}
        if encoding == "delta":
            entry["encoding"] = "delta"
        layers.append(entry)
        blobs.append(blob)
        offset += len(blob)
    h = dict(header)
    h["hours"] = [header["hours"][i] for i in keep]
    h["layers"] = layers
    head = json.dumps(h, separators=(",", ":")).encode()
    version = 2 if encoding == "delta" else 1
    return b"SFWX" + struct.pack("<HI", version, len(head)) + head + b"".join(blobs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out")
    p.add_argument("--area", default="solent", choices=sorted(AREAS))
    p.add_argument("--model", default="gfs", choices=sorted(PROVIDERS))
    p.add_argument("--run", help="model run, e.g. 2026-12-06T12 (default: newest complete)")
    p.add_argument("--hours", type=int, default=120)
    p.add_argument("--keep-online", metavar="URL",
                   help="copy this run's files from the site at URL if it already has them")
    p.add_argument("--compare-sizes", action="store_true",
                   help="also print pack sizes with and without delta encoding")
    p.add_argument("--copy-online-only", metavar="URL",
                   help="just copy whatever pack the site at URL has (used when a build fails)")
    a = p.parse_args()
    if a.copy_online_only:
        ok = copy_online(a.copy_online_only, a.area, a.out)
        print("Copied the online pack" if ok else "Nothing online to copy")
        sys.exit(0)
    built = build(a.out, a.area, a.model, a.run, a.hours, a.keep_online, a.compare_sizes)
    # For the workflow: whether anything new was made.
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write("%s_built=%s\n" % (a.model.replace("-", "_"), "true" if built else "false"))
    sys.exit(0)
