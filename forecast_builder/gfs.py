"""NOAA GFS (wind, gusts) and GFS-Wave (waves), both on 0.25 degree
global grids, from NOAA's free copy on Amazon S3 (no account needed).

Every GFS file has a small text ".idx" index saying where each field
starts, so only the wanted fields are downloaded (HTTP range requests).
Runs come every 6 hours and reach 384 hours; GFS-Wave's global 0.25
degree grid has the same points as the atmosphere's.
"""

import datetime as dt
import os

from . import grid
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
    """Reads one hour's GFS fields on the 0.25 degree global grid."""

    def __init__(self, run):
        self.run = run
        self.grid = GRID

    def _entries(self, kind, hour):
        raw = fetch(url(self.run, kind, hour) + ".idx")
        return None if raw is None else read_idx(raw.decode())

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
        return out

    def sea(self):
        kind, var = LAND
        entries = self._entries(kind, 0) or {}
        if var not in entries:
            raise RuntimeError("No land mask in GFS run")
        return grid.decode_global(fetch(url(self.run, kind, 0), entries[var]), GRID) < 0.5
