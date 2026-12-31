"""Copernicus Marine currents, each forecast on its own (cmems.py), with
made-up data, so no account or network is needed."""

import datetime as dt
import gzip
import json
import sys
import types

import numpy as np
import pytest

from forecast_builder import __main__ as cli
from forecast_builder import build, cmems, models
from forecast_builder.sfwx import unpack

RUN = dt.datetime(2026, 12, 10, 0, tzinfo=dt.timezone.utc)


def quiet(*_):
    pass


def read(path):
    with open(path, "rb") as f:
        return unpack(gzip.decompress(f.read()))


def test_four_forecasts_each_its_own_model():
    for key in ("cmems-glo", "cmems-nws", "cmems-ibi", "cmems-med"):
        spec = models.SPECS[key]
        # Only currents: no other model's layers in these files.
        assert list(spec.layers) == ["current_u", "current_v"]
        assert spec.providers["coast"] == key + "-coast"
        assert cli.source_for(key, RUN).region.key == key
        assert any("Copernicus Marine" in c for c in spec.credits)
    assert models.CMEMS_GLO.world and models.CMEMS_GLO.band_stride == 6
    assert not models.CMEMS_NWS.world and not models.CMEMS_NWS.band_stride
    # ECMWF's and GFS's own layers are untouched by this.
    assert "current_u" not in models.ICON_EU.layers


def test_grids_line_up_with_coast_squares():
    for key, square in (("cmems-glo", "n50w002"), ("cmems-nws", "n50w002"),
                        ("cmems-ibi", "n43w009"), ("cmems-med", "n43e005")):
        g = cmems.REGIONS[key].grid
        names = [n for n, _, _ in models.listed_coast_squares(g)]
        assert square in names, key
        assert g.points(1) in (12, 50, 40, 25)
    nws = cmems.REGIONS["cmems-nws"].grid
    assert (nws.south, nws.west) == (46, -16) and nws.north == pytest.approx(62.7)


def test_every_hour_of_the_week():
    # The tide turns within hours on every day, so no gaps.
    hours = models.CMEMS_NWS.hours()
    assert hours == list(range(169))
    assert models.CMEMS_NWS.common(hours) == hours
    assert models.CMEMS_GLO.common(hours) == hours  # band tiles too
    # Other models are unchanged.
    assert models.ICON_EU.common(models.ICON_EU.hours()) == models.forecast_hours(120)


def test_latest_run_is_midnight_today():
    now = dt.datetime(2026, 12, 10, 16, 50, tzinfo=dt.timezone.utc)
    assert cmems.latest_run(now=now) == RUN


def test_latest_run_waits_for_the_days_update():
    morning = dt.datetime(2026, 12, 10, 9, 10, tzinfo=dt.timezone.utc)
    yesterday = RUN - dt.timedelta(days=1)
    # The North-West Shelf reaches 7 days from the day it is made: still
    # yesterday's forecast (ending 6 days from today), so yesterday's run.
    old_end = yesterday + dt.timedelta(hours=168)
    assert cmems.latest_run(now=morning, key="cmems-nws", end_of=lambda r: old_end) == yesterday
    # Today's update is in: today's.
    new_end = RUN + dt.timedelta(hours=168)
    assert cmems.latest_run(now=morning, key="cmems-nws", end_of=lambda r: new_end) == RUN
    # A forecast that ends an hour short still counts.
    assert cmems.latest_run(now=morning, key="cmems-glo",
                            end_of=lambda r: RUN + dt.timedelta(hours=239)) == RUN
    # Can't tell, or late in the day: today's, as before.
    assert cmems.latest_run(now=morning, key="cmems-nws", end_of=lambda r: None) == RUN
    late = dt.datetime(2026, 12, 10, 20, 10, tzinfo=dt.timezone.utc)
    assert cmems.latest_run(now=late, key="cmems-nws", end_of=lambda r: old_end) == RUN


def test_latest_run_waits_while_the_update_is_going_in(monkeypatch):
    # Seen 2026-12-29: the new times were there, the last 30 hours empty.
    class DatasetUpdating(Exception):
        pass

    def open_dataset(raise_if_updating=False, **_):
        assert raise_if_updating
        raise DatasetUpdating("being updated")

    monkeypatch.setitem(sys.modules, "copernicusmarine", types.SimpleNamespace(
        open_dataset=open_dataset, DatasetUpdating=DatasetUpdating))
    morning = dt.datetime(2026, 12, 10, 9, 10, tzinfo=dt.timezone.utc)
    late = morning.replace(hour=20)
    for key in cmems.REGIONS:
        assert cmems.latest_run(now=morning, key=key) == RUN - dt.timedelta(days=1), key
        assert cmems.latest_run(now=late, key=key) == RUN, key


def test_each_forecast_reaches_its_own_end():
    assert {k: r.hours for k, r in cmems.REGIONS.items()} == {
        "cmems-glo": 240, "cmems-nws": 168, "cmems-ibi": 240, "cmems-med": 120,
        "waves-nws": 168, "waves-bal": 168, "waves-med": 168}


def small(key="cmems-nws"):
    return cmems.box(49, 52, -3, 0, 0.02) if key == "cmems-nws" else None


def opener_for(g, u=0.5, v=-0.25, missing=()):
    """Source data a bit coarser than [g] with land in the north-east."""
    lats = np.arange(g.south - 0.1, g.north + 0.1, 0.0135)
    lons = np.arange(g.west - 0.1, g.east + 0.1, 0.03)
    asked = []

    def opener(t):
        asked.append(t)
        if t in missing:
            return None
        a = np.full((len(lats), len(lons)), u, np.float32)
        b = np.full((len(lats), len(lons)), v, np.float32)
        land = (lats[:, None] > 51.5) & (lons[None, :] > -1)
        a[land] = b[land] = np.nan
        return a, b, lats, lons

    return opener, asked


def test_build_coast_squares_every_hour(tmp_path):
    g = small()
    opener, asked = opener_for(g, missing={RUN + dt.timedelta(hours=7)})
    spec = models.CMEMS_NWS
    src = cmems.Source("cmems-nws", RUN, opener=opener, log=quiet, g=g)
    hours = spec.hours(9)
    index = build.build(str(tmp_path), src, RUN, hours, spec=spec, log=quiet,
                        coast_base="../coast/", coast_list=_list(tmp_path, ["n50w002", "n51w001"]))
    assert sorted(asked)[0] == RUN and len(asked) == 10
    assert index["provider"] == "cmems-nws"
    assert index["hours"] == list(range(10))
    assert index["coastVersions"] == {}
    assert index["worldDegrees"] == [] and index["bandTiles"] == []
    squares = json.load(open(tmp_path / "main" / "coast.json"))["squares"]
    assert squares == ["n50w002", "n51w001"]
    h, layers = read(tmp_path / "coast" / "coast" / "n50w002.sfwx.gz")
    assert h["provider"] == "cmems-nws-coast" and h["hours"] == list(range(10))
    assert any("NWSHELF_ANALYSISFORECAST_PHY_004_013" in c for c in h["credits"])
    assert set(layers) == {"current_u", "current_v"}
    u = layers["current_u"]
    assert u.shape == (10, 51, 51)
    assert u[0, 0, 0] == pytest.approx(0.5)
    assert layers["current_v"][3, 10, 10] == pytest.approx(-0.25)
    # Hour 7 had no data: left empty, not made up.
    assert np.isnan(u[7]).all()
    # Land (north-east of the second square) stays empty; sea is kept.
    _, layers = read(tmp_path / "coast" / "coast" / "n51w001.sfwx.gz")
    u2 = layers["current_u"]
    assert np.isnan(u2[0, -1, -1]) and not np.isnan(u2[0, 0, 0])


def _list(tmp_path, names):
    p = tmp_path / "squares.txt"
    p.write_text("\n".join(names) + "\n")
    return str(p)


def test_a_failing_time_is_tried_twice_then_left_out():
    g = small()
    logs, calls = [], []

    def opener(t):
        calls.append(t)
        raise OSError("service down")

    src = cmems.Source("cmems-nws", RUN, opener=opener, log=logs.append, retry_after=0, g=g)
    assert src.fields(3) == {}
    assert len(calls) == 2 and src.failures == 1
    assert "left out" in logs[0]
    assert not src.sea().any()


def test_times_past_the_end_of_the_forecast_are_left_out_quietly():
    logs, calls = [], []

    def opener(t):
        calls.append(t)
        raise ValueError("Some of your subset selection [...] for the time dimension "
                         "exceed the dataset coordinates [...]")

    src = cmems.Source("cmems-med", RUN, opener=opener, log=logs.append, retry_after=0, g=small())
    assert src.fields(150) == {}
    assert len(calls) == 1 and logs == [] and src.failures == 0


def test_open_adds_circulation_and_tide_and_tries_other_names(monkeypatch):
    xr = pytest.importorskip("xarray")
    asked = []
    t = RUN + dt.timedelta(hours=5)

    def open_dataset(dataset_id, variables, **_):
        asked.append(dataset_id)
        if dataset_id == "old-name":
            raise ValueError("unknown dataset")
        lat, lon = np.array([50.0, 50.5]), np.array([-1.0, -0.5])
        times = np.array([np.datetime64(t.replace(tzinfo=None))])
        data = {v: (("time", "latitude", "longitude"),
                    np.full((1, 2, 2), {"uo": 0.1, "utide": 0.7, "vo": -0.2, "vtide": 0.3}[v],
                            np.float32)) for v in variables}
        return xr.Dataset(data, coords={"time": times, "latitude": lat, "longitude": lon})

    monkeypatch.setitem(sys.modules, "copernicusmarine",
                        types.SimpleNamespace(open_dataset=open_dataset))
    region = cmems.Region("x", "X", "X_PRODUCT", ["old-name", "new-name"],
                          ("uo", "utide"), ("vo", "vtide"), cmems.box(50, 50.5, -1, -0.5, 0.5),
                          168)
    state = {}
    u, v, lats, lons = cmems._open(region, t, state)
    assert u[0, 0] == pytest.approx(0.8) and v[0, 0] == pytest.approx(0.1)
    assert asked == ["old-name", "new-name"] and state["dataset"] == "new-name"
    # The name that worked is used from then on.
    cmems._open(region, t, state)
    assert asked[-1] == "new-name" and len(asked) == 3
    # No time close enough: nothing.
    assert cmems._open(region, t + dt.timedelta(hours=3), state) is None


def test_a_tide_marked_with_the_start_of_its_hour_is_put_on_the_hour():
    lats, lons = np.array([50.0, 50.5]), np.array([-1.0, -0.5])
    asked = []

    def tide(t):
        hours = (t - RUN).total_seconds() / 3600
        return np.full((2, 2), np.cos(2 * np.pi * hours / 12.42))

    def open_at(t):  # the value of half an hour later
        asked.append(t)
        if t > RUN + dt.timedelta(hours=9):
            return None
        later = tide(t + dt.timedelta(minutes=30))
        return later, 2 * later, lats, lons

    opener = cmems.on_the_hour(open_at)
    for hour in range(10):
        t = RUN + dt.timedelta(hours=hour)
        u, v, la, lo = opener(t)
        assert u[0, 0] == pytest.approx(tide(t)[0, 0], abs=0.035)
        assert v[0, 0] == pytest.approx(2 * u[0, 0])
        assert la is lats and lo is lons
    assert len(asked) == 11  # each hour read once
    assert opener(RUN + dt.timedelta(hours=10)) is None  # past the end


def test_only_the_global_currents_are_put_on_the_hour(monkeypatch):
    assert [k for k, r in cmems.REGIONS.items() if r.hour_begins] == ["cmems-glo"]
    asked = []
    monkeypatch.setattr(cmems, "_open", lambda region, t, state: asked.append(t))
    cmems.Source("cmems-ibi", RUN).opener(RUN)
    assert asked == [RUN]


# Waves, each sea's forecast on its own site.


def test_wave_forecasts_hold_only_waves():
    for key, square, points in (("waves-nws", "n50w002", 50), ("waves-bal", "n60e024", 50),
                                ("waves-med", "n43e005", 25)):
        spec, region = models.SPECS[key], cmems.REGIONS[key]
        assert list(spec.layers) == ["wave_height", "wave_period", "wave_from"]
        assert spec.layers == {k: models.WAVES[k] for k in spec.layers}
        assert list(region.layers) == list(spec.layers)
        assert not spec.world and not spec.band_stride
        assert spec.hours()[-1] == 168 and spec.hours() == models.forecast_hours(168)
        assert cli.source_for(key, RUN).region is region
        assert region.product in spec.credits[0]
        assert region.grid.points(1) == points
        assert square in [n for n, _, _ in models.listed_coast_squares(region.grid)]


def test_wave_run_waits_for_the_days_update():
    morning = dt.datetime(2026, 12, 10, 9, 10, tzinfo=dt.timezone.utc)
    yesterday = RUN - dt.timedelta(days=1)
    # Where each forecast ended before the day's update (2026-12-29), counted
    # from 00 UTC the day before: past the 7 days built, and still yesterday's.
    for key, hours in (("waves-nws", 167), ("waves-bal", 228), ("waves-med", 251)):
        end = yesterday + dt.timedelta(hours=hours)
        assert cmems.latest_run(now=morning, key=key, end_of=lambda r: end) == yesterday, key
        assert cmems.latest_run(now=morning, key=key,
                                end_of=lambda r: end + dt.timedelta(days=1)) == RUN, key


def test_build_wave_squares(tmp_path):
    g = cmems.box(49, 52, -3, 0, 0.02)
    lats, lons = np.arange(48.9, 52.1, 0.0135), np.arange(-3.1, 0.1, 0.03)

    def opener(t):
        shape = (len(lats), len(lons))
        height = np.full(shape, 1.23, np.float32)
        height[(lats > 51.5)] = np.nan
        return height, np.full(shape, 6.4, np.float32), np.full(shape, 268, np.float32), lats, lons

    spec = models.WAVES_NWS
    src = cmems.Source("waves-nws", RUN, opener=opener, log=quiet, g=g)
    index = build.build(str(tmp_path), src, RUN, spec.hours(54), spec=spec, log=quiet,
                        coast_base="../coast/", coast_list=_list(tmp_path, ["n50w002", "n51w001"]))
    assert index["hours"][-2:] == [48, 54] and index["coastVersions"] == {}
    h, layers = read(tmp_path / "coast" / "coast" / "n50w002.sfwx.gz")
    assert h["provider"] == "waves-nws-coast"
    assert layers["wave_height"][0, 5, 5] == pytest.approx(1.2)
    assert layers["wave_period"][3, 5, 5] == pytest.approx(6.5)
    assert layers["wave_from"][3, 5, 5] == pytest.approx(270)
    _, layers = read(tmp_path / "coast" / "coast" / "n51w001.sfwx.gz")
    assert np.isnan(layers["wave_height"][0, -1, -1])


def test_waves_open_reads_one_variable_for_each_layer(monkeypatch):
    xr = pytest.importorskip("xarray")
    values = {"VHM0": 1.5, "VTPK": 7.0, "VMDR": 240.0}

    def open_dataset(dataset_id, variables, **_):
        assert variables == list(values)
        data = {v: (("time", "latitude", "longitude"), np.full((1, 2, 2), values[v], np.float32))
                for v in variables}
        return xr.Dataset(data, coords={
            "time": np.array([np.datetime64(RUN.replace(tzinfo=None))]),
            "latitude": np.array([50.0, 50.5]), "longitude": np.array([-1.0, -0.5])})

    monkeypatch.setitem(sys.modules, "copernicusmarine",
                        types.SimpleNamespace(open_dataset=open_dataset))
    got = cmems._open(cmems.REGIONS["waves-nws"], RUN, {})
    assert [float(a[0, 0]) for a in got[:3]] == [1.5, 7.0, 240.0]


def test_a_regional_forecast_is_not_smeared_past_its_edges():
    # Source 2 W to 1 E on a grid from 4 W to 3 E: nothing outside it.
    lats, lons = np.arange(50, 51.01, 0.1), np.arange(-2, 1.01, 0.1)
    out = cmems.to_grid(np.ones((len(lats), len(lons)), np.float32), lats, lons,
                        cmems.box(50, 51, -4, 3, 0.1))
    assert np.isnan(out[:, :19]).all() and np.isnan(out[:, 52:]).all()
    assert (out[:, 20:51] == 1).all()
