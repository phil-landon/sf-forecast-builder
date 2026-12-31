"""Ocean surface currents and coastal waves from Copernicus Marine, each
model on its own.

Four Copernicus Marine ocean forecasts of the current, each built into its own files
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

The global forecast marks each hour's value with the time the hour begins,
so read as it stands its tide comes half an hour early (seen in its tide
heights at 979 tide gauges in 51 countries: 31 minutes, slow and quick waves
alike). The current on the hour is the mean of the hour before and the hour
after it (on_the_hour).

Three more are Copernicus Marine's wave forecasts, which show the
shelter behind islands and headlands that a 9 km forecast can't (height,
peak period and the direction waves come from). Its Iberia-Biscay-Ireland
one is left out: against wave buoys in December 2026 it was no closer than
ECMWF's.

| Key | Forecast | Files | Grid |
| --- | --- | --- | --- |
| waves-nws | North-West Shelf (NWSHELF_ANALYSISFORECAST_WAV_004_014) | coast | 0.02 degree |
| waves-bal | Baltic (BALTICSEA_ANALYSISFORECAST_WAV_003_010) | coast | 0.02 degree |
| waves-med | Mediterranean (MEDSEA_ANALYSISFORECAST_WAV_006_017) | coast | 0.04 degree |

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

import collections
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
    cols_ok = c >= 0
    if len(lons) * (lons[-1] - lons[0]) / (len(lons) - 1) > span - 1:
        cols_ok[:] = True  # a world grid: the last gap before wrapping round
    c = np.where(c < 0, 0, c)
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
    out[:, ~cols_ok] = np.nan
    return out


CREDIT = ("Generated using E.U. Copernicus Marine Service Information, %s. "
          "The data has been moved to a regular grid, cut to small areas and rounded.")


class Region:
    """One Copernicus Marine forecast: where to read it and the grid it
    is moved to. [datasets] are tried in order (names have changed over
    the years); [east] and [north] are the variables added up for each
    part of the current. [hour_begins]: its values are marked with the time
    their hour begins, and belong to the middle of it."""

    def __init__(self, key, name, product, datasets, east, north, g, hours, hour_begins=False):
        self.hour_begins = hour_begins
        self.key, self.name, self.product = key, name, product
        self.datasets, self.grid = datasets, g
        # What each layer is made of: the variables added up for it.
        self.layers = {"current_u": tuple(east), "current_v": tuple(north)}
        # How far ahead the forecast reaches from 00 UTC on the day it is made.
        self.hours = self.reach = hours
        self.credits = ["Ocean surface currents (%s, tide included): %s" % (
            name, CREDIT % ("%s (%s)" % (name, product)))]


class WaveRegion(Region):
    """One Copernicus Marine wave forecast. [reach] is how far ahead it
    goes from 00 UTC on the day it is made, when that is more than the
    [hours] built."""

    def __init__(self, key, name, product, datasets, g, hours, reach=None):
        super().__init__(key, name, product, datasets, (), (), g, hours)
        self.reach = reach or hours
        # Peak period and the direction waves come from, as the weather
        # models' files have them.
        self.layers = {"wave_height": ("VHM0",), "wave_period": ("VTPK",),
                       "wave_from": ("VMDR",)}
        self.credits = ["Coastal wave forecasts (%s): %s" % (
            name, CREDIT % ("%s (%s)" % (name, product)))]


def box(south, north, west, east, step):
    """A regional grid from [south]/[west] to [north]/[east] at [step]."""
    return grid.Grid(south, west, step, int(round((north - south) / step)) + 1,
                     int(round((east - west) / step)) + 1)


REGIONS = {r.key: r for r in (
    Region("cmems-glo", "Global Ocean Physics Analysis and Forecast",
           "GLOBAL_ANALYSISFORECAST_PHY_001_024",
           ["cmems_mod_glo_phy_anfc_merged-uv_PT1H-i"],
           ("uo", "utide"), ("vo", "vtide"), grid.Grid.world(1 / 12), 240,
           hour_begins=True),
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
    # Seven days of waves: a fine grid adds nothing further ahead. [reach] is
    # past where the day before's last update ends (228 hours for the Baltic,
    # 251 for the Mediterranean, seen 2026-12-29).
    WaveRegion("waves-nws", "Atlantic - European North West Shelf - Wave Analysis and "
               "Forecast", "NWSHELF_ANALYSISFORECAST_WAV_004_014",
               ["cmems_mod_nws_wav_anfc_1.5km_PT1H-i"], box(46, 63, -16, 13, 0.02), 168),
    WaveRegion("waves-bal", "Baltic Sea Wave Analysis and Forecast",
               "BALTICSEA_ANALYSISFORECAST_WAV_003_010",
               ["cmems_mod_bal_wav_anfc_PT1H-i"], box(53, 66, 9, 31, 0.02), 168, reach=222),
    WaveRegion("waves-med", "Mediterranean Sea Waves Analysis and Forecast",
               "MEDSEA_ANALYSISFORECAST_WAV_006_017",
               ["cmems_mod_med_wav_anfc_4.2km_PT1H-i"], box(30, 46, -6, 37, 0.04), 168,
               reach=250),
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


class BeingUpdated(Exception):
    """The day's update is only partly in: its times are there before all of
    their figures are."""


def dataset_end(region):
    """The last time [region]'s forecast holds, or None if it can't be read.
    Raises [BeingUpdated] while the day's update is going in."""
    import copernicusmarine  # only needed for real builds

    start = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1)
    for name in region.datasets:
        try:
            ds = copernicusmarine.open_dataset(
                dataset_id=name, variables=[next(iter(region.layers.values()))[0]],
                start_datetime=start.strftime("%Y-%m-%dT%H:%M:%S"),
                raise_if_updating=True)
        except copernicusmarine.DatasetUpdating as e:
            raise BeingUpdated(str(e)) from e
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
    reaches more than half a day further than yesterday's did, and the
    update is finished), else 00 UTC yesterday, so the site keeps the build it has. After LATE_HOUR, or
    when the end can't be read, or with no [key], 00 UTC today."""
    now = now or dt.datetime.now(dt.timezone.utc)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if key is None or now.hour >= LATE_HOUR:
        return today
    region = REGIONS[key]
    try:
        end = end_of(region)
    except BeingUpdated:
        return today - dt.timedelta(days=1)
    if end is None or end >= today + dt.timedelta(hours=region.reach - 12):
        return today
    return today - dt.timedelta(days=1)


def _open(region, time, state):
    """(one array for each layer, then lats, lons) at [time] from [region], or None when the
    forecast has no time within TOLERANCE of it."""
    import copernicusmarine  # only needed for real builds

    start, end = time - TOLERANCE, time + TOLERANCE
    names = [state["dataset"]] if state.get("dataset") else region.datasets
    last_error = None
    for name in names:
        try:
            ds = copernicusmarine.open_dataset(
                dataset_id=name, variables=[v for parts in region.layers.values() for v in parts],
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

            return tuple(add(parts) for parts in region.layers.values()) + (
                ds["latitude"].values, ds["longitude"].values)
        finally:
            ds.close()
    raise last_error or RuntimeError("no dataset for %s" % region.key)


def on_the_hour(open_at):
    """[open_at] (_open's answer for a time) for a forecast whose values are
    marked with the time their hour begins: the mean of the hour that ends at a
    time and the one that starts then. Times are asked for in order, so the
    last few are kept and hardly any is read twice."""
    kept, lock = collections.OrderedDict(), threading.Lock()

    def read(time):
        with lock:
            if time in kept:
                return kept[time]
        got = open_at(time)
        with lock:
            kept[time] = got
            while len(kept) > 4:
                kept.popitem(last=False)
        return got

    def opener(time):
        after = read(time)
        if after is None:
            return None
        before = read(time - dt.timedelta(hours=1))
        if before is None:
            return after
        return tuple((a + b) / 2 for a, b in zip(before[:-2], after[:-2])) + tuple(after[-2:])

    return opener


class Source:
    """One Copernicus forecast's currents or waves on its region's grid, read one
    forecast time at a time (build.build). [opener] and [g] (a smaller
    grid) are for tests: opener is time -> (each layer, lats, lons) or None."""

    def __init__(self, key, run, opener=None, log=print, retry_after=10, time_limit=TIME_LIMIT,
                 g=None):
        self.region = REGIONS[key]
        self.run, self.grid, self.log = run, g or self.region.grid, log
        state = {}
        if opener is None:
            def opener(t):
                return _open(self.region, t, state)
            if self.region.hour_begins:
                opener = on_the_hour(opener)
        self.opener = opener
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
        lats, lons = got[-2:]
        out = {layer: to_grid(values, lats, lons, self.grid)
               for layer, values in zip(self.region.layers, got)}
        with self._lock:
            if self._sea is None:
                self._sea = ~np.isnan(next(iter(out.values())))
        return out

    def sea(self):
        """Sea points (where the first time read had a value)."""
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
