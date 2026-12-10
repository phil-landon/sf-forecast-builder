"""Where ECMWF's free 0.1 degree forecast files are, and how to read them.

ECMWF publishes its IFS forecast as open data under CC BY 4.0. Since the
20 October 2026 06 UTC run it is published at 0.1 degrees (about 9 km) as
well as 0.25 degrees. Each forecast step is one GRIB2 file per stream
("oper" for the atmosphere, "wave" for the wave model) with a JSON-lines
".index" file next to it that says where each field starts and how long
it is, so only the wanted fields are downloaded (HTTP range requests).

The 00 and 12 UTC runs go to 360 hours (3-hourly to 144, then 6-hourly);
the 06 and 18 UTC runs stop at 90 hours, so only 00 and 12 are used.
"""

import datetime as dt
import json
import os
import threading
import time
import urllib.error
import urllib.request

import numpy as np

from . import copernicus, grid, rain as rain_

BASE = os.environ.get("ECMWF_OPEN_DATA_URL", "https://storage.googleapis.com/ecmwf-open-data")
RESOLUTION = "0p1"
USER_AGENT = "forecast-builder/0.1"
RUN_EVERY_HOURS = 12

# Layer name -> (stream, ECMWF short names to try, units, scale)
LAYERS = {
    "wind_u": ("oper", ("10u",), "m/s", 0.1),
    "wind_v": ("oper", ("10v",), "m/s", 0.1),
    # Strongest gust since the previous step; ECMWF has used several names.
    "gust": ("oper", ("10fg", "10fg3", "10fg6"), "m/s", 0.2),
    "wave_height": ("wave", ("swh",), "m", 0.1),
    "wave_period": ("wave", ("pp1d",), "s", 0.5),  # peak period
    "wave_from": ("wave", ("mwd",), "deg", 5.0),  # mean direction, from
    # Ocean surface currents from the ocean model coupled to IFS (the way
    # the water flows, east and north parts). Ocean circulation, not
    # tidal streams: used only when Copernicus Marine's currents, which
    # include the tide, can't be had (copernicus.py).
    "current_u": ("oper", ("sve",), "m/s", 0.05),
    "current_v": ("oper", ("svn",), "m/s", 0.05),
    # Average rain (all precipitation) since the previous time, worked out
    # from "tp", the total since the start of the run (metres of water).
    "rain": ("oper", ("tp",), "mm/h", 0.1),
}
# Layers made from two forecast times rather than read as they are.
DERIVED = ("rain",)
LAND_MASK = ("oper", "lsm")

CREDITS = [
    "Wind, rain, wave and ocean current forecasts: ECMWF open data, IFS model. Copyright European "
    "Centre for Medium-Range Weather Forecasts (ECMWF), licensed under CC BY "
    "4.0. The data has been cut to small areas and rounded. ECMWF accepts no "
    "liability for errors or omissions in the data.",
]


def url(run, stream, hour, suffix="grib2"):
    d, h = run.strftime("%Y%m%d"), run.strftime("%H")
    return "%s/%s/%sz/ifs/%s/%s/%s%s0000-%dh-%s-fc-sfc.%s" % (
        BASE, d, h, RESOLUTION, stream, d, h, hour, stream, suffix)


def fetch(address, byte_range=None, tries=4):
    """The bytes at [address] (or None if it isn't there). [byte_range] is
    (first, last) with last None for "to the end". Used for every model."""
    err = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(address, headers={"User-Agent": USER_AGENT})
            if byte_range:
                a, b = byte_range
                req.add_header("Range", "bytes=%d-%s" % (a, "" if b is None else b))
            with urllib.request.urlopen(req, timeout=120) as r:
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
    raise RuntimeError("Could not download %s: %s" % (address, err))


def read_index(text):
    """{param: (first_byte, last_byte)} for the single-level fields in an
    ECMWF .index file (one JSON object per line)."""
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


def pick(names, entries):
    """The first of [names] that the index has, or None."""
    return next((n for n in names if n in entries), None)


def index(run, stream, hour):
    raw = fetch(url(run, stream, hour, "index"))
    return None if raw is None else read_index(raw.decode())


def latest_run(last_hour, now=None, has=None):
    """The newest 00 or 12 UTC run whose last wanted step is out for both
    streams, looking back two days. [has] is for tests."""
    has = has or (lambda r, s, h: fetch(url(r, s, h, "index")) is not None)
    now = now or dt.datetime.now(dt.timezone.utc)
    run = now.replace(minute=0, second=0, microsecond=0,
                      hour=now.hour // RUN_EVERY_HOURS * RUN_EVERY_HOURS)
    for _ in range(48 // RUN_EVERY_HOURS):
        if all(has(run, s, last_hour) for s in ("oper", "wave")):
            return run
        run -= dt.timedelta(hours=RUN_EVERY_HOURS)
    raise RuntimeError("No complete ECMWF 0.1 degree run in the last two days")


class Source:
    """Reads one hour's fields from ECMWF's 0.1 degree files, with the
    ocean currents from Copernicus Marine (tide included) when its
    credentials are set ([currents] for tests: a copernicus.Currents, or
    None). Tests swap in a fake with the same methods."""

    def __init__(self, run, currents="auto"):
        self.run = run
        if currents == "auto":
            currents = copernicus.Currents(grid.GLOBAL) if copernicus.configured() else None
        self.currents = currents
        self.grid = grid.GLOBAL
        self._index = {}
        self._totals = {}
        self._lock = threading.Lock()

    def extra_credits(self):
        """Credits for data from elsewhere that went into the files."""
        return list(copernicus.CREDITS) if self.currents and self.currents.used else []

    def _entries(self, stream, hour):
        key = (stream, hour)
        if key not in self._index:
            self._index[key] = index(self.run, stream, hour)
        return self._index[key]

    def field(self, stream, names, hour):
        entries = self._entries(stream, hour)
        if not entries:
            return None
        name = pick(names, entries)
        if name is None:
            return None
        raw = fetch(url(self.run, stream, hour), entries[name])
        return None if raw is None else grid.decode_global(raw)

    def rain_total(self, hour):
        """Rain since the start of the run at [hour], in mm (0 at hour 0),
        or None. Kept, as the next time needs it too."""
        if hour == 0:
            return np.zeros((self.grid.rows, self.grid.cols), np.float32)
        with self._lock:
            if hour in self._totals:
                return self._totals[hour]
        stream, names, _, _ = LAYERS["rain"]
        vals = self.field(stream, names, hour)
        total = None if vals is None else vals * 1000.0  # metres -> mm
        with self._lock:
            self._totals[hour] = total
        return total

    def rain(self, hour):
        """Average rain in mm an hour since the previous forecast time."""
        before = rain_.previous_hour(hour)
        if before is None:
            return None
        now, then = self.rain_total(hour), self.rain_total(before)
        if now is None or then is None:
            return None
        return rain_.rain_rate(now, then, hour - before)

    def fields(self, hour):
        """{layer: float32 array on self.grid} for one forecast hour."""
        out = {}
        for layer, (stream, names, _, _) in LAYERS.items():
            if layer == "gust" and hour == 0:
                continue  # "strongest since the last step" means nothing at the start
            if layer in DERIVED:
                continue
            vals = self.field(stream, names, hour)
            if vals is not None:
                out[layer] = vals
        rain = self.rain(hour)
        if rain is not None:
            out["rain"] = rain
        if self.currents is not None and out:
            c = self.currents.at(self.run.replace(tzinfo=None) + dt.timedelta(hours=hour))
            if c is not None:  # else ECMWF's own, without the tide
                out["current_u"], out["current_v"] = c
        return out

    def sea(self):
        stream, name = LAND_MASK
        for hour in (0, 3, 6):
            f = self.field(stream, (name,), hour)
            if f is not None:
                return f < 0.5
        raise RuntimeError("No land-sea mask in this run")
