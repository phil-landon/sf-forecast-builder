"""Reads ERA5 10 m wind from the public Zarr copy on Google Cloud
(ARCO-ERA5, 0.25 degrees, hourly). No account is needed.

One chunk holds the whole world at one hour (about 3 MB), so a year of
6-hourly wind is about 9 GB to read and nothing is kept on disk.
"""

import datetime as dt
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numcodecs import Blosc

BASE = ("https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
        "full_37-1h-0p25deg-chunk-1.zarr-v3/")
EPOCH = dt.datetime(1900, 1, 1)
EVERY_HOURS = 6
U, V, LAND = "10m_u_component_of_wind", "10m_v_component_of_wind", "land_sea_mask"


def fetch(path, tries=5):
    """The bytes at [path], trying again after a dropped connection."""
    for n in range(tries):
        try:
            with urllib.request.urlopen(BASE + path, timeout=90) as r:
                return r.read()
        except OSError:
            if n == tries - 1:
                raise
            time.sleep(2 ** n)


def to_standard(field, stride):
    """ERA5's rows run south from 90 N and its columns east from 0. Returns
    every [stride]-th point with row 0 at 90 S and column 0 at 180 W, and
    180 E repeated at the end so that readers can blend across it."""
    f = field[::-1]
    f = np.roll(f, field.shape[1] // 2, axis=1)
    f = np.concatenate([f, f[:, :1]], axis=1)
    return f[::stride, ::stride]


class Era5:
    """The real source. Tests use one with the same two methods."""

    def __init__(self, workers=16):
        self.workers = workers

    def last_time(self):
        """The end of the final (quality-checked) data."""
        day = json.loads(fetch(".zattrs"))["valid_time_stop"]
        return dt.datetime.fromisoformat(day) + dt.timedelta(hours=23)

    def _field(self, name, when):
        i = int((when - EPOCH).total_seconds() // 3600)
        raw = Blosc().decode(fetch("%s/%d.0.0" % (name, i)))
        field = np.frombuffer(raw, "<f4").reshape(721, 1440)
        if not np.isfinite(field).all():
            raise ValueError("ERA5 has no %s for %s" % (name, when))
        return field

    def land(self, stride):
        """The share of land, 0 to 1, at every [stride]-th point."""
        return to_standard(self._field(LAND, dt.datetime(2020, 1, 1)), stride)

    def winds(self, times, strides):
        """For each of [strides], the wind as [2 (u, v)][times][rows][cols]
        in m/s. Each field is read once and only its kept points stay in
        memory."""
        def one(job):
            k, name, when = job
            field = self._field(name, when)
            return k, name, [to_standard(field, s).copy() for s in strides]

        out = [np.empty((2, len(times), 720 // s + 1, 1440 // s + 1), "f4") for s in strides]
        jobs = [(k, n, t) for k, t in enumerate(times) for n in (U, V)]
        with ThreadPoolExecutor(self.workers) as pool:
            for k, name, cuts in pool.map(one, jobs):
                for o, cut in zip(out, cuts):
                    o[0 if name == U else 1, k] = cut
        return out
