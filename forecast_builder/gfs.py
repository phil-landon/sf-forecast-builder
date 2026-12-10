"""NOAA GFS (wind, gusts, rain) and GFS-Wave (waves), both on 0.25 degree
global grids, from NOAA's free copy on Amazon S3 (no account needed).

Every GFS file has a small text ".idx" index saying where each field
starts, so only the wanted fields are downloaded (HTTP range requests).
Runs come every 6 hours and reach 384 hours; GFS-Wave's global 0.25
degree grid has the same points as the atmosphere's.
"""

import datetime as dt
import os
import threading

import numpy as np

from . import copernicus, grid, rain as rain_
from .ecmwf import fetch

BUCKET = os.environ.get("GFS_URL", "https://noaa-gfs-bdp-pds.s3.amazonaws.com")
STEP = 0.25
GRID = grid.Grid.world(STEP)
RUN_EVERY_HOURS = 6

# Layer name -> (file kind, GRIB "VAR:level")
LAYERS = {
    "wind_u": ("atmos", "UGRD:10 m above ground"),
    "wind_v": ("atmos", "VGRD:10 m above ground"),
    "gust": ("atmos", "GUST:surface"),  # the gust at that moment
    "wave_height": ("wave", "HTSGW:surface"),
    "wave_period": ("wave", "PERPW:surface"),  # peak period
    "wave_from": ("wave", "DIRPW:surface"),  # peak direction, from
}
LAND = ("atmos", "LAND:surface")
# Rain since the start of the run (kg/m2, the same as mm). Each file also
# has the rain since the last 6-hourly reset under the same name, so the
# time range picks the right one.
RAIN_TOTAL = ("atmos", "APCP:surface:0-%d hour acc fcst")


def url(run, kind, hour):
    d, h = run.strftime("%Y%m%d"), run.strftime("%H")
    if kind == "atmos":
        return "%s/gfs.%s/%s/atmos/gfs.t%sz.pgrb2.0p25.f%03d" % (BUCKET, d, h, h, hour)
    return "%s/gfs.%s/%s/wave/gridded/gfswave.t%sz.global.0p25.f%03d.grib2" % (BUCKET, d, h, h, hour)


def read_idx(text):
    """{"VAR:level": (first_byte, last_byte or None)} from a GRIB .idx
    file (lines like "1:0:d=2026120912:UGRD:10 m above ground:...")."""
    rows = [line.split(":") for line in text.strip().splitlines() if line.count(":") >= 4]
    out = {}
    for i, r in enumerate(rows):
        start = int(r[1])
        end = int(rows[i + 1][1]) - 1 if i + 1 < len(rows) else None
        out.setdefault(r[3] + ":" + r[4], (start, end))
    return out


def read_idx_ranges(text):
    """Like read_idx, keyed "VAR:level:time range" (such as "APCP:surface:0-6
    hour acc fcst"), for fields that come more than once."""
    rows = [line.split(":") for line in text.strip().splitlines() if line.count(":") >= 5]
    out = {}
    for i, r in enumerate(rows):
        start = int(r[1])
        end = int(rows[i + 1][1]) - 1 if i + 1 < len(rows) else None
        out.setdefault(":".join(r[3:6]), (start, end))
    return out


def latest_run(last_hour, now=None, has=None):
    """The newest run whose [last_hour] is out for both kinds of file,
    looking back two days. [has] is for tests."""
    has = has or (lambda r, k, h: fetch(url(r, k, h) + ".idx", tries=2) is not None)
    now = now or dt.datetime.now(dt.timezone.utc)
    run = now.replace(minute=0, second=0, microsecond=0,
                      hour=now.hour // RUN_EVERY_HOURS * RUN_EVERY_HOURS)
    for _ in range(48 // RUN_EVERY_HOURS):
        if all(has(run, k, last_hour) for k in ("atmos", "wave")):
            return run
        run -= dt.timedelta(hours=RUN_EVERY_HOURS)
    raise RuntimeError("No complete GFS run in the last two days")


class Source:
    """Reads one hour's GFS fields on the 0.25 degree global grid, with
    backup ocean currents from Copernicus Marine when its credentials are
    set ([currents] for tests: a copernicus.Currents, or None)."""

    def __init__(self, run, currents="auto"):
        self.run = run
        self.grid = GRID
        self._totals = {}
        self._lock = threading.Lock()
        if currents == "auto":
            currents = copernicus.Currents(GRID) if copernicus.configured() else None
        self.currents = currents

    def extra_credits(self):
        """Credits for data from elsewhere that went into the files."""
        return list(copernicus.CREDITS) if self.currents and self.currents.used else []

    def _idx(self, kind, hour):
        raw = fetch(url(self.run, kind, hour) + ".idx")
        return None if raw is None else raw.decode()

    def _entries(self, kind, hour):
        text = self._idx(kind, hour)
        return None if text is None else read_idx(text)

    def rain_total(self, hour):
        """Rain since the start of the run at [hour] in mm (0 at hour 0),
        or None. Kept, as the next time needs it too."""
        if hour == 0:
            return np.zeros((GRID.rows, GRID.cols), np.float32)
        with self._lock:
            if hour in self._totals:
                return self._totals[hour]
        kind, var = RAIN_TOTAL
        text = self._idx(kind, hour)
        span = None if text is None else read_idx_ranges(text).get(var % hour)
        raw = fetch(url(self.run, kind, hour), span) if span else None
        total = grid.decode_global(raw, GRID) if raw else None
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
        out = {}
        for kind in ("atmos", "wave"):
            entries = self._entries(kind, hour)
            if not entries:
                continue
            for layer, (k, var) in LAYERS.items():
                if k == kind and var in entries:
                    raw = fetch(url(self.run, kind, hour), entries[var])
                    if raw:
                        out[layer] = grid.decode_global(raw, GRID)
        rain = self.rain(hour)
        if rain is not None:
            out["rain"] = rain
        if self.currents is not None and out:
            c = self.currents.at(self.run.replace(tzinfo=None) + dt.timedelta(hours=hour))
            if c is not None:
                out["current_u"], out["current_v"] = c
        return out

    def sea(self):
        kind, var = LAND
        entries = self._entries(kind, 0) or {}
        if var not in entries:
            raise RuntimeError("No land mask in GFS run")
        return grid.decode_global(fetch(url(self.run, kind, 0), entries[var]), GRID) < 0.5
