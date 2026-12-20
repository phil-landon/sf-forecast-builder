"""Where ECMWF's free 0.1 degree forecast files are, and how to read them.

ECMWF publishes its IFS forecast as open data under CC BY 4.0, at 0.25
degrees and, since the 20 October 2026 06 UTC run, at 0.1 degrees (about
9 km) as well. Each forecast step is one GRIB2 file per stream ("oper"
for the atmosphere, "wave" for the wave model) with a JSON-lines ".index"
file next to it that says where each field starts and how long it is, so
only the wanted fields are downloaded (HTTP range requests).

Four runs a day. The 00 and 12 UTC runs go to 360 hours (3-hourly to
144, then 6-hourly); the 06 and 18 UTC runs go to 144 hours (checked on
the real files, December 2026; ECMWF's pages still said 90). A 06 or 18
UTC run is built with the hours after its end taken from the run 6 hours
before it (its "tail"), so every build still reaches 15 days.

A whole run comes out at once: the 0.25 degree files about 7.5 hours
after the run's time, the 0.1 degree files about 2 hours after those
(measured on the Google and Amazon copies, 20 December 2026). So the
world files and band tiles, which are averaged or thinned to 0.5 degrees
and coarser anyway, are read from the 0.25 degree files, and only the
coast squares wait for the 0.1 degree ones.
"""

import datetime as dt
import json
import os
import threading
import time
import urllib.error
import urllib.request

import numpy as np

from . import grid, rain as rain_

BASE = os.environ.get("ECMWF_OPEN_DATA_URL", "https://storage.googleapis.com/ecmwf-open-data")
RESOLUTION = "0p1"  # the default, for the coast squares
# Resolution -> (grid, ending of the file names before the extension).
RESOLUTIONS = {"0p1": (grid.GLOBAL, "-sfc"), "0p25": (grid.Grid.world(0.25), "")}
USER_AGENT = "forecast-builder/0.1"
RUN_EVERY_HOURS = 6
LONG_RUN_HOURS = 360  # 00 and 12 UTC
SHORT_RUN_HOURS = 144  # 06 and 18 UTC

# Layer name -> (stream, ECMWF short names to try, units, scale)
LAYERS = {
    "wind_u": ("oper", ("10u",), "m/s", 0.1),
    "wind_v": ("oper", ("10v",), "m/s", 0.1),
    # Strongest gust since the previous step; ECMWF has used several names.
    "gust": ("oper", ("10fg", "10fg3", "10fg6"), "m/s", 0.2),
    "wave_height": ("wave", ("swh",), "m", 0.1),
    "wave_period": ("wave", ("pp1d",), "s", 0.5),  # peak period
    "wave_from": ("wave", ("mwd",), "deg", 5.0),  # mean direction, from
    # No ocean currents: ECMWF's own (sve/svn) leave out the tide, and
    # Copernicus Marine's are built into files of their own (cmems.py).
    # Average rain (all precipitation) since the previous time, worked out
    # from "tp", the total since the start of the run (metres of water).
    "rain": ("oper", ("tp",), "mm/h", 0.1),
}
# Layers made from two forecast times rather than read as they are.
DERIVED = ("rain",)
LAND_MASK = ("oper", "lsm")

CREDITS = [
    "Wind, rain and wave forecasts: ECMWF open data, IFS model. Copyright European "
    "Centre for Medium-Range Weather Forecasts (ECMWF), licensed under CC BY "
    "4.0. The data has been cut to small areas and rounded. ECMWF accepts no "
    "liability for errors or omissions in the data.",
]


def url(run, stream, hour, suffix="grib2", resolution=RESOLUTION):
    d, h = run.strftime("%Y%m%d"), run.strftime("%H")
    ending = RESOLUTIONS[resolution][1]
    return "%s/%s/%sz/ifs/%s/%s/%s%s0000-%dh-%s-fc%s.%s" % (
        BASE, d, h, resolution, stream, d, h, hour, stream, ending, suffix)


def run_hours(run):
    """The last forecast hour of [run]: 360 at 00 and 12 UTC, 144 at 06
    and 18 UTC."""
    return LONG_RUN_HOURS if run.hour % 12 == 0 else SHORT_RUN_HOURS


def tail_run(run):
    """The run whose hours fill in after [run]'s end (the run 6 hours
    before a 06 or 18 UTC run), or None for a 00 or 12 UTC run."""
    return None if run.hour % 12 == 0 else run - dt.timedelta(hours=RUN_EVERY_HOURS)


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


def index(run, stream, hour, resolution=RESOLUTION):
    raw = fetch(url(run, stream, hour, "index", resolution))
    return None if raw is None else read_index(raw.decode())


def latest_run(last_hour=LONG_RUN_HOURS, now=None, has=None, resolution=RESOLUTION):
    """The newest run that is out for both streams, looking back two days:
    out to [last_hour] (or its own end, if sooner), and for a 06 or 18 UTC
    run with its tail out to [last_hour] too. [has] is for tests."""
    has = has or (lambda r, s, h: fetch(url(r, s, h, "index", resolution)) is not None)
    now = now or dt.datetime.now(dt.timezone.utc)
    run = now.replace(minute=0, second=0, microsecond=0,
                      hour=now.hour // RUN_EVERY_HOURS * RUN_EVERY_HOURS)

    def out(r, h):
        return all(has(r, s, h) for s in ("oper", "wave"))

    for _ in range(48 // RUN_EVERY_HOURS):
        own = min(last_hour, run_hours(run))
        tail = tail_run(run)
        if out(run, own) and (tail is None or last_hour <= own or out(tail, last_hour)):
            return run
        run -= dt.timedelta(hours=RUN_EVERY_HOURS)
    raise RuntimeError("No complete ECMWF %s run in the last two days" % resolution)


class Source:
    """Reads one hour's fields from ECMWF's 0.1 or 0.25 degree files
    ([resolution]). For a 06 or 18 UTC run, hours after its end come from
    [tail] (by default a Source for the run 6 hours before). Tests swap in
    a fake with the same methods."""

    def __init__(self, run, resolution=RESOLUTION, tail=None):
        self.run, self.resolution = run, resolution
        self.grid = RESOLUTIONS[resolution][0]
        self.last_hour = run_hours(run)
        before = tail_run(run)
        if tail is None and before is not None:
            tail = Source(before, resolution)
        self.tail = tail
        self._index = {}
        self._totals = {}
        self._lock = threading.Lock()

    def tail_info(self, hours):
        """{"run", "fromHour"} if any of [hours] come from the tail, else
        None: written into the index so a reader can tell."""
        later = [h for h in hours if h > self.last_hour]
        if self.tail is None or not later:
            return None
        return {"run": self.tail.run.strftime("%Y-%m-%dT%H:%M:%SZ"), "fromHour": later[0]}

    def _entries(self, stream, hour):
        key = (stream, hour)
        if key not in self._index:
            self._index[key] = index(self.run, stream, hour, self.resolution)
        return self._index[key]

    def field(self, stream, names, hour):
        entries = self._entries(stream, hour)
        if not entries:
            return None
        name = pick(names, entries)
        if name is None:
            return None
        raw = fetch(url(self.run, stream, hour, resolution=self.resolution), entries[name])
        return None if raw is None else grid.decode_global(raw, self.grid)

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
        if hour > self.last_hour and self.tail is not None:
            # The same moment, counted from the tail's own run time.
            offset = int((self.run - self.tail.run).total_seconds() // 3600)
            return self.tail.fields(hour + offset)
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
        return out

    def sea(self):
        stream, name = LAND_MASK
        for hour in (0, 3, 6):
            f = self.field(stream, (name,), hour)
            if f is not None:
                return f < 0.5
        raise RuntimeError("No land-sea mask in this run")
