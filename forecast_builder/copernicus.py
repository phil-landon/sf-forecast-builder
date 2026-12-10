"""Ocean surface currents from Copernicus Marine, tide included.

ECMWF's own currents (sve/svn) leave out the tide, which is most of the
current on continental shelves and along coasts, and GFS has none. So
the ECMWF and GFS files take their currents only from the Copernicus Marine
global ocean forecast GLOBAL_ANALYSISFORECAST_PHY_001_024: its "surface
merged currents" (SMOC), the sum of the ocean circulation, the tide
(FES2014) and the waves' Stokes drift (utotal, vtotal), on Mercator
Ocean's 1/12 degree (about 9 km) grid, every hour (instantaneous), about
10 days ahead, updated daily. Where they can't be had, the files have no
currents (better none than tide-free ones that look like slack water).

Copernicus Marine data is free, including for commercial use, with
credit. It needs a (free) account: set COPERNICUSMARINE_SERVICE_USERNAME
and COPERNICUSMARINE_SERVICE_PASSWORD. Without them, or if anything goes
wrong, the GFS files are built without currents, as before.

Data comes through the copernicusmarine toolbox, which reads only the
chunks needed for one time over the whole world.
"""

import datetime as dt
import os
import threading
import time as time_mod

import numpy as np

DATASET = os.environ.get("CMEMS_CURRENTS_DATASET", "cmems_mod_glo_phy_anfc_merged-uv_PT1H-i")
USER_VAR, PASSWORD_VAR = "COPERNICUSMARINE_SERVICE_USERNAME", "COPERNICUSMARINE_SERVICE_PASSWORD"
# Longest wait for one time's currents; past it they are left out, so a
# slow or stuck service never holds up the GFS build.
TIME_LIMIT = float(os.environ.get("CMEMS_TIME_LIMIT", "240"))
# Hourly values are on the hour (hourly means, in the older dataset, at
# the half hour), so the nearest stamp is at most half an hour away.
TOLERANCE = dt.timedelta(minutes=45)


def variables(dataset):
    """The east and north current variables to read from [dataset]: the
    totals (circulation + tide + wave drift) from the merged currents,
    else the circulation alone."""
    return ("utotal", "vtotal") if "merged-uv" in dataset else ("uo", "vo")

CREDITS = [
    "Ocean surface currents (tide, ocean circulation and wave drift): "
    "Generated using E.U. Copernicus Marine Service Information, Global "
    "Ocean Physics Analysis and Forecast (GLOBAL_ANALYSISFORECAST_PHY_001_024). "
    "The data has been regridded, cut to small areas and rounded.",
]


def configured(env=None):
    """True if Copernicus Marine credentials are set."""
    env = os.environ if env is None else env
    return bool(env.get(USER_VAR)) and bool(env.get(PASSWORD_VAR))


def nearest_index(source, target):
    """For each value in [target], the index of the nearest value in the
    evenly spaced, increasing [source]; -1 where it is more than half a
    step outside [source]."""
    source = np.asarray(source, dtype=np.float64)
    step = (source[-1] - source[0]) / (len(source) - 1)
    i = np.rint((np.asarray(target, dtype=np.float64) - source[0]) / step).astype(int)
    i[(i < 0) | (i >= len(source))] = -1
    return i


def to_grid(values, lats, lons, g):
    """[values] ([lat][lon], NaN on land) on the target grid [g]. On a
    coarser grid (0.2 degrees or more) each target point is the mean of the
    3 x 3 source points round the nearest one (sea only); on a finer one
    it is the nearest source point, so narrow tidal channels keep their
    speed. NaN where no point used is sea or the source doesn't reach.
    Longitudes wrap round the world."""
    values = np.asarray(values, dtype=np.float32)
    lons = np.asarray(lons, dtype=np.float64)
    tlat = g.lat0 + g.step * np.arange(g.rows)
    tlon = g.lon0 + g.step * np.arange(g.cols)
    # Longitudes into the source's range, so 180 E finds 180 W.
    span = 360.0
    tlon = (tlon - lons[0]) % span + lons[0]
    r, c = nearest_index(lats, tlat), nearest_index(lons, tlon)
    if (c < 0).any():  # the last gap before wrapping round
        c[c < 0] = 0
    total = np.zeros((g.rows, g.cols), np.float64)
    count = np.zeros((g.rows, g.cols), np.int32)
    rows_ok = r >= 0
    rr = np.where(rows_ok, r, 0)
    n_rows, n_cols = values.shape
    near = (0,) if g.step < 0.2 else (-1, 0, 1)
    for dr in near:
        ri = np.clip(rr + dr, 0, n_rows - 1)
        for dc in near:
            ci = (c + dc) % n_cols
            v = values[ri][:, ci]
            ok = ~np.isnan(v)
            total += np.where(ok, v, 0)
            count += ok
    out = np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)
    out[~rows_ok] = np.nan
    return out


def _open(time):
    """The surface currents at [time] from Copernicus Marine, as
    (u, v, latitudes, longitudes), or None if the dataset has no time
    within TOLERANCE."""
    import copernicusmarine  # only needed when credentials are set

    start, end = time - TOLERANCE, time + TOLERANCE
    east, north = variables(DATASET)
    extra = {} if "merged-uv" in DATASET else {"minimum_depth": 0, "maximum_depth": 1}
    ds = copernicusmarine.open_dataset(
        dataset_id=DATASET, variables=[east, north],
        start_datetime=start.strftime("%Y-%m-%dT%H:%M:%S"),
        end_datetime=end.strftime("%Y-%m-%dT%H:%M:%S"),
        **extra,
    )
    try:
        if ds.sizes.get("time", 0) == 0:
            return None
        one = ds.sel(time=np.datetime64(time.replace(tzinfo=None)), method="nearest")
        if "depth" in one.dims:
            one = one.isel(depth=0)
        return (one[east].values, one[north].values,
                ds["latitude"].values, ds["longitude"].values)
    finally:
        ds.close()


class Currents:
    """Surface currents on a model's grid at any time. [opener] is for
    tests: time -> (u, v, lats, lons) or None. After a failure it stops
    asking (and says why once), so a GFS build never waits on it."""

    def __init__(self, g, opener=_open, log=print, retry_after=5, time_limit=TIME_LIMIT):
        self.grid, self.opener, self.log = g, opener, log
        self.retry_after, self.time_limit = retry_after, time_limit
        self.failed = False
        self.used = False
        self.times = 0  # forecast times with currents, for the run's log
        self._lock = threading.Lock()

    def at(self, time):
        """(u, v) in m/s on the grid at [time], or None."""
        if self.failed:
            return None
        try:
            try:
                got = self._limited(time)
            except TimeoutError:
                raise
            except Exception:  # one more try, for a network blip
                time_mod.sleep(self.retry_after)
                got = self._limited(time)
        except Exception as e:  # account, network or format trouble
            with self._lock:
                if not self.failed:
                    self.failed = True
                    self.log("::warning::Copernicus Marine currents left out: %s" % e)
            return None
        if got is None:
            return None
        u, v, lats, lons = got
        with self._lock:
            self.used = True
            self.times += 1
        return to_grid(u, lats, lons, self.grid), to_grid(v, lats, lons, self.grid)

    def _limited(self, time):
        """self.opener(time), or TimeoutError after self.time_limit seconds.
        The call runs on a daemon thread, which a stuck download can't
        keep alive past the end of the build."""
        box = {}

        def run():
            try:
                box["value"] = self.opener(time)
            except BaseException as e:  # handed back to the caller
                box["error"] = e

        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(self.time_limit)
        if t.is_alive():
            raise TimeoutError("no answer in %.0f s" % self.time_limit)
        if "error" in box:
            raise box["error"]
        return box.get("value")
