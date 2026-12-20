"""Ocean surface currents from Copernicus Marine, each model on its own.

Four Copernicus Marine ocean forecasts, each built into its own files
(and published on its own site), so no file mixes sources:

| Key | Forecast | Files | Grid |
| --- | --- | --- | --- |
| cmems-glo | Global (GLOBAL_ANALYSISFORECAST_PHY_001_024) | world, band, coast | 1/12 degree |
| cmems-nws | North-West Shelf (NWSHELF_ANALYSISFORECAST_PHY_004_013) | coast | 0.02 degree |
| cmems-ibi | Iberia-Biscay-Ireland (IBI_ANALYSISFORECAST_PHY_005_001) | coast | 0.025 degree |
| cmems-med | Mediterranean (MEDSEA_ANALYSISFORECAST_PHY_006_013) | coast | 0.04 degree |

The current is the one a boat sails in: ocean circulation plus tide.
The global forecast gives them apart (uo/vo and utide/vtide in its
"surface merged currents"); its wave drift (Stokes drift) is left out,
since it moves only the top few centimetres and a boat's speeds already
allow for the waves. The regional forecasts have the tide in their own
surface currents (uo/vo, instantaneous). They are moved to a regular grid
by taking the nearest point, so narrow tidal channels keep their speed.
Every hour of the week is kept: the tide turns within hours on every
day, and its part of the current stays as good days ahead.

Copernicus Marine data is free, including for commercial use, with
credit. It needs a (free) account: COPERNICUSMARINE_SERVICE_USERNAME and
COPERNICUSMARINE_SERVICE_PASSWORD.

The forecasts are updated once a day, around midday UTC (global about 12,
Iberia-Biscay-Ireland about 14), and reach 10 days (global and
Iberia-Biscay-Ireland), 7 (North-West Shelf) or 5 (Mediterranean 15-minute
currents) ahead. A build starts at 00 UTC today. It counts as today's
only once the forecast reaches further than yesterday's did
(latest_run), so a build waits for the day's update instead of
publishing yesterday's forecast again.
"""

import datetime as dt
import os
import threading
import time as time_mod

import numpy as np

from . import grid

USER_VAR, PASSWORD_VAR = "COPERNICUSMARINE_SERVICE_USERNAME", "COPERNICUSMARINE_SERVICE_PASSWORD"
# Hourly values are on the hour (15-minute ones on the quarter hour), so
# the nearest stamp is well inside this.
TOLERANCE = dt.timedelta(minutes=45)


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


CREDIT = ("Generated using E.U. Copernicus Marine Service Information, %s. "
          "The data has been moved to a regular grid, cut to small areas and rounded.")


class Region:
    """One Copernicus Marine forecast: where to read it and the grid it
    is moved to. [datasets] are tried in order (names have changed over
    the years); [east] and [north] are the variables added up for each
    part of the current."""

    def __init__(self, key, name, product, datasets, east, north, g, hours):
        self.key, self.name, self.product = key, name, product
        self.datasets, self.east, self.north, self.grid = datasets, east, north, g
        # How far ahead the forecast reaches from 00 UTC on the day it is made.
        self.hours = hours
        self.credits = ["Ocean surface currents (%s, tide included): %s" % (
            name, CREDIT % ("%s (%s)" % (name, product)))]


def box(south, north, west, east, step):
    """A regional grid from [south]/[west] to [north]/[east] at [step]."""
    return grid.Grid(south, west, step, int(round((north - south) / step)) + 1,
                     int(round((east - west) / step)) + 1)


REGIONS = {r.key: r for r in (
    Region("cmems-glo", "Global Ocean Physics Analysis and Forecast",
           "GLOBAL_ANALYSISFORECAST_PHY_001_024",
           ["cmems_mod_glo_phy_anfc_merged-uv_PT1H-i"],
           ("uo", "utide"), ("vo", "vtide"), grid.Grid.world(1 / 12), 240),
    Region("cmems-nws", "Atlantic - European North West Shelf - Ocean Physics "
           "Analysis and Forecast", "NWSHELF_ANALYSISFORECAST_PHY_004_013",
           ["cmems_mod_nws_phy-cur_anfc_1.5km-2D_PT1H-i",
            "cmems_mod_nws_phycur_anfc_1.5km-2D_PT1H-i"],
           ("uo",), ("vo",), box(46, 62.7, -16, 13, 0.02), 168),
    Region("cmems-ibi", "Atlantic-Iberian Biscay Irish - Ocean Physics Analysis "
           "and Forecast", "IBI_ANALYSISFORECAST_PHY_005_001",
           ["cmems_mod_ibi_phy-cur_anfc_0.027deg-2D_PT15M-i",
            "cmems_mod_ibi_phy_anfc_0.027deg-2D_PT15M-i"],
           ("uo",), ("vo",), box(26, 56, -19, 5, 0.025), 240),
    Region("cmems-med", "Mediterranean Sea Physics Analysis and Forecast",
           "MEDSEA_ANALYSISFORECAST_PHY_006_013",
           ["cmems_mod_med_phy-cur_anfc_4.2km_PT15M-i",
            "cmems_mod_med_phy-cur_anfc_4.2km-2D_PT15M-i"],
           ("uo",), ("vo",), box(30.2, 45.96, -17.28, 36.28, 0.04), 120),
)}

# What the toolbox says when a time is past the end of the forecast (the
# Mediterranean one reaches about 5 days ahead): left out quietly.
PAST_THE_END = "exceed the dataset coordinates"

# Longest wait for one time; past it the time is tried once more, then
# left out.
TIME_LIMIT = 300


# Past this hour (UTC) a build goes ahead with what there is, even if the
# day's update has not come, as builds did before.
LATE_HOUR = 20


def dataset_end(region):
    """The last time [region]'s forecast holds, or None if it can't be read."""
    import copernicusmarine  # only needed for real builds

    start = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1)
    for name in region.datasets:
        try:
            ds = copernicusmarine.open_dataset(
                dataset_id=name, variables=[region.east[0]],
                start_datetime=start.strftime("%Y-%m-%dT%H:%M:%S"))
        except Exception:  # unknown name: try the next
            continue
        try:
            t = ds["time"].values[-1]
            return dt.datetime.fromisoformat(str(t)[:19]).replace(tzinfo=dt.timezone.utc)
        except Exception:
            return None
        finally:
            ds.close()
    return None


def latest_run(_last_hour=None, now=None, key=None, end_of=dataset_end):
    """00 UTC today once [key]'s forecast has had today's update (it
    reaches more than half a day further than yesterday's did), else 00
    UTC yesterday, so the site keeps the build it has. After LATE_HOUR, or
    when the end can't be read, or with no [key], 00 UTC today."""
    now = now or dt.datetime.now(dt.timezone.utc)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if key is None or now.hour >= LATE_HOUR:
        return today
    region = REGIONS[key]
    end = end_of(region)
    if end is None or end >= today + dt.timedelta(hours=region.hours - 12):
        return today
    return today - dt.timedelta(days=1)


def _open(region, time, state):
    """(u, v, lats, lons) at [time] from [region], or None when the
    forecast has no time within TOLERANCE of it."""
    import copernicusmarine  # only needed for real builds

    start, end = time - TOLERANCE, time + TOLERANCE
    names = [state["dataset"]] if state.get("dataset") else region.datasets
    last_error = None
    for name in names:
        try:
            ds = copernicusmarine.open_dataset(
                dataset_id=name, variables=list(region.east + region.north),
                start_datetime=start.strftime("%Y-%m-%dT%H:%M:%S"),
                end_datetime=end.strftime("%Y-%m-%dT%H:%M:%S"),
            )
        except Exception as e:  # unknown name: try the next
            last_error = e
            continue
        if state.get("dataset") != name:
            state["dataset"] = name
            print("::notice::%s: reading %s" % (region.key, name))
        try:
            if ds.sizes.get("time", 0) == 0:
                return None
            one = ds.sel(time=np.datetime64(time.replace(tzinfo=None)), method="nearest")
            if abs(one["time"].values - np.datetime64(time.replace(tzinfo=None))) > \
                    np.timedelta64(int(TOLERANCE.total_seconds()), "s"):
                return None
            if "depth" in one.dims:
                one = one.isel(depth=0)

            def add(parts):
                total = None
                for p in parts:
                    v = np.asarray(one[p].values, dtype=np.float32)
                    total = v if total is None else total + v
                return total

            return add(region.east), add(region.north), ds["latitude"].values, ds["longitude"].values
        finally:
            ds.close()
    raise last_error or RuntimeError("no dataset for %s" % region.key)


class Source:
    """One Copernicus forecast's currents on its region's grid, read one
    forecast time at a time (build.build). [opener] and [g] (a smaller
    grid) are for tests: opener is time -> (u, v, lats, lons) or None."""

    def __init__(self, key, run, opener=None, log=print, retry_after=10, time_limit=TIME_LIMIT,
                 g=None):
        self.region = REGIONS[key]
        self.run, self.grid, self.log = run, g or self.region.grid, log
        state = {}
        self.opener = opener or (lambda t: _open(self.region, t, state))
        self.retry_after, self.time_limit = retry_after, time_limit
        self._sea = None
        self._lock = threading.Lock()
        self.failures = 0

    def fields(self, hour):
        time = self.run + dt.timedelta(hours=hour)
        got = None
        for attempt in range(2):
            try:
                got = self._limited(time)
                break
            except Exception as e:  # network or service trouble
                if PAST_THE_END in str(e):
                    break  # the forecast stops before this time: nothing to try
                if attempt == 0:
                    time_mod.sleep(self.retry_after)
                    continue
                with self._lock:
                    self.failures += 1
                self.log("::warning::%s: hour %d left out: %s" % (self.region.key, hour, e))
        if got is None:
            return {}
        u, v, lats, lons = got
        u = to_grid(u, lats, lons, self.grid)
        v = to_grid(v, lats, lons, self.grid)
        with self._lock:
            if self._sea is None:
                self._sea = ~np.isnan(u)
        return {"current_u": u, "current_v": v}

    def sea(self):
        """Sea points (where the first time read had a current)."""
        if self._sea is None:
            return np.zeros((self.grid.rows, self.grid.cols), bool)
        return self._sea

    def _limited(self, time):
        """self.opener(time) on a daemon thread, or TimeoutError after
        self.time_limit seconds, so a stuck download can't hold up the
        build."""
        box_ = {}

        def run():
            try:
                box_["value"] = self.opener(time)
            except BaseException as e:  # handed back to the caller
                box_["error"] = e

        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(self.time_limit)
        if t.is_alive():
            raise TimeoutError("no answer in %.0f s" % self.time_limit)
        if "error" in box_:
            raise box_["error"]
        return box_.get("value")
