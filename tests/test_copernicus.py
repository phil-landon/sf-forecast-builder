import datetime as dt

import numpy as np
import pytest

from forecast_builder import build, copernicus, gfs, grid, models
from forecast_builder.sfwx import unpack

RUN = dt.datetime(2026, 12, 10, 0, tzinfo=dt.timezone.utc)

# A small stand-in for the 1/12 degree source: 1 degree, 80 S to 90 N,
# 180 W to 179 E (no repeated column), as Copernicus lays it out.
LATS = np.arange(-80.0, 90.5, 1.0)
LONS = np.arange(-180.0, 180.0, 1.0)


def field(value=0.4):
    v = np.full((len(LATS), len(LONS)), value, np.float32)
    v[LATS > 85] = np.nan  # "land" in the far north
    return v


def test_configured_needs_both_names():
    assert not copernicus.configured({})
    assert not copernicus.configured({copernicus.USER_VAR: "a"})
    assert copernicus.configured({copernicus.USER_VAR: "a", copernicus.PASSWORD_VAR: "b"})


def test_nearest_index_and_out_of_range():
    i = copernicus.nearest_index(LATS, [-90.0, -80.4, 0.2, 90.0, 91.0])
    assert i.tolist() == [-1, 0, 80, 170, -1]


def test_to_grid_means_sea_points_and_wraps():
    v = field()
    v[90, 0] = 1.3  # 10 N, 180 W: one strong point
    g = grid.Grid.world(2.0)
    out = copernicus.to_grid(v, LATS, LONS, g)
    assert out.shape == (g.rows, g.cols)
    r10 = g.points(100.0)  # row of 10 N
    # 180 W and 180 E (the repeated last column) see the same 3 x 3 box,
    # which wraps across the date line: (1.3 + 8 * 0.4) / 9
    assert out[r10, 0] == pytest.approx((1.3 + 8 * 0.4) / 9, abs=1e-5)
    assert out[r10, -1] == pytest.approx(out[r10, 0])
    assert np.isnan(out[0]).all()  # 90 S: the source stops at 80 S
    assert np.isnan(out[-1]).all()  # 90 N: all land
    assert out[g.points(50.0), 10] == pytest.approx(0.4)


def test_currents_at_asks_for_the_time_and_stops_after_a_failure():
    asked, logs = [], []

    def opener(t):
        asked.append(t)
        if len(asked) >= 2:
            raise RuntimeError("bad login")
        return field(0.5), field(-0.2), LATS, LONS

    c = copernicus.Currents(gfs.GRID, opener=opener, log=logs.append, retry_after=0)
    u, v = c.at(dt.datetime(2026, 12, 10, 6))
    assert u.shape == (gfs.GRID.rows, gfs.GRID.cols)
    assert np.nanmax(np.abs(u - 0.5)) < 1e-6 and np.nanmax(np.abs(v + 0.2)) < 1e-6
    assert c.used
    assert c.at(dt.datetime(2026, 12, 10, 9)) is None  # the failure
    assert c.at(dt.datetime(2026, 12, 10, 12)) is None  # not asked again
    assert len(asked) == 3  # the failing time was tried twice
    assert len(logs) == 1 and "bad login" in logs[0]


def test_currents_missing_time_is_none():
    c = copernicus.Currents(gfs.GRID, opener=lambda t: None, log=lambda *_: None)
    assert c.at(dt.datetime(2026, 12, 20)) is None and not c.used


def test_gfs_source_adds_currents_at_the_valid_time(monkeypatch):
    times = []

    def opener(t):
        times.append(t)
        return field(0.3), field(0.1), LATS, LONS

    s = gfs.Source(RUN, currents=copernicus.Currents(gfs.GRID, opener=opener))
    monkeypatch.setattr(s, "_entries", lambda kind, hour: None)
    monkeypatch.setattr(s, "rain", lambda hour: np.zeros((gfs.GRID.rows, gfs.GRID.cols),
                                                         np.float32))
    out = s.fields(9)
    assert times == [dt.datetime(2026, 12, 10, 9)]
    assert float(out["current_u"][400, 400]) == pytest.approx(0.3)
    assert s.extra_credits() == copernicus.CREDITS


def test_gfs_without_credentials_has_no_currents(monkeypatch):
    monkeypatch.delenv(copernicus.USER_VAR, raising=False)
    s = gfs.Source(RUN)
    assert s.currents is None and s.extra_credits() == []


class FakeGfs:
    """GFS fields, optionally with backup currents (and their credit)."""

    def __init__(self, currents):
        self.grid = gfs.GRID
        self.with_currents = currents
        self.land = np.zeros((gfs.GRID.rows, gfs.GRID.cols), bool)

    def sea(self):
        return ~self.land

    def extra_credits(self):
        return list(copernicus.CREDITS) if self.with_currents else []

    def fields(self, hour):
        f = np.full((gfs.GRID.rows, gfs.GRID.cols), 2.0, np.float32)
        out = {"wind_u": f, "wind_v": f.copy()}
        if self.with_currents:
            out["current_u"] = np.full_like(f, 0.6)
            out["current_v"] = np.full_like(f, -0.3)
        return out


@pytest.mark.parametrize("with_currents", [True, False])
def test_gfs_files_carry_currents_and_their_credit(tmp_path, with_currents):
    import gzip
    index = build.build(str(tmp_path), FakeGfs(with_currents), RUN, [0, 3, 6], spec=models.GFS,
                        only_band={"n50w005"}, workers=2, log=lambda *_: None)
    with open(tmp_path / "main" / "band" / "n50w005.h48.sfwx.gz", "rb") as f:
        h, layers = unpack(gzip.decompress(f.read()))
    with open(tmp_path / "main" / "world" / "r1" / "f006.sfwx.gz", "rb") as f:
        wh, world = unpack(gzip.decompress(f.read()))
    credit = copernicus.CREDITS[0]
    if with_currents:
        assert layers["current_u"][0, 0, 0] == pytest.approx(0.6)
        assert np.nanmax(np.abs(world["current_v"] + 0.3)) < 0.051
        assert credit in h["credits"] and credit in wh["credits"] and credit in index["credits"]
        assert h["credits"][0] == models.GFS_CREDITS[0]
    else:
        # No empty current layers: readers would think GFS has currents.
        assert "current_u" not in layers and "current_u" not in world
        assert credit not in h["credits"] and credit not in index["credits"]


def test_currents_try_twice_before_giving_up():
    calls = []

    def opener(t):
        calls.append(t)
        if len(calls) == 1:
            raise OSError("connection reset")
        return field(), field(), LATS, LONS

    c = copernicus.Currents(gfs.GRID, opener=opener, log=lambda *_: None, retry_after=0)
    assert c.at(dt.datetime(2026, 12, 10, 3)) is not None and not c.failed


def test_a_stuck_service_is_given_up_on():
    import threading
    stuck = threading.Event()
    logs = []
    c = copernicus.Currents(gfs.GRID, opener=lambda t: stuck.wait(5), log=logs.append,
                            retry_after=0, time_limit=0.2)
    assert c.at(dt.datetime(2026, 12, 10, 3)) is None and c.failed
    assert "no answer" in logs[0]
    stuck.set()


def test_reads_the_totals_with_the_tide_by_default():
    assert "merged-uv" in copernicus.DATASET
    assert copernicus.variables(copernicus.DATASET) == ("utotal", "vtotal")
    assert copernicus.variables("cmems_mod_glo_phy_anfc_0.083deg_PT1H-m") == ("uo", "vo")


def test_to_grid_on_a_fine_grid_keeps_the_nearest_point():
    # A narrow tidal channel: one strong point among weak ones keeps its
    # speed on a grid finer than 0.2 degrees, not averaged away.
    v = field()
    v[130, 180] = 2.0  # 50 N, 0 E
    g = grid.Grid(45, -5, 0.1, 101, 101)
    out = copernicus.to_grid(v, LATS, LONS, g)
    assert out[g.points(5.0), g.points(5.0)] == pytest.approx(2.0)  # 50 N, 0 E
    assert out[g.points(5.0), g.points(4.0)] == pytest.approx(0.4)  # 50 N, 1 W


def test_ecmwf_source_takes_copernicus_currents_over_its_own(monkeypatch):
    from forecast_builder import ecmwf

    times = []

    def opener(t):
        times.append(t)
        return field(0.6), field(-0.3), LATS, LONS

    g = grid.Grid.world(1.0)
    s = ecmwf.Source(RUN, currents=copernicus.Currents(g, opener=opener))
    own = np.full((g.rows, g.cols), 0.05, np.float32)  # ECMWF's, no tide
    monkeypatch.setattr(s, "field", lambda stream, names, hour: own)
    monkeypatch.setattr(s, "rain", lambda hour: None)
    out = s.fields(6)
    assert times == [dt.datetime(2026, 12, 10, 6)]
    assert float(out["current_u"][130, 180]) == pytest.approx(0.6)
    assert float(out["current_v"][130, 180]) == pytest.approx(-0.3)
    assert float(out["wind_u"][130, 180]) == pytest.approx(0.05)
    assert s.extra_credits() == copernicus.CREDITS


def test_ecmwf_has_no_currents_when_copernicus_fails(monkeypatch):
    from forecast_builder import ecmwf

    def opener(t):
        raise RuntimeError("service down")

    g = grid.Grid.world(1.0)
    s = ecmwf.Source(RUN, currents=copernicus.Currents(
        g, opener=opener, log=lambda *_: None, retry_after=0))
    asked = []

    def field(stream, names, hour):
        asked.append(names)
        return np.full((g.rows, g.cols), 0.05, np.float32)

    monkeypatch.setattr(s, "field", field)
    monkeypatch.setattr(s, "rain", lambda hour: None)
    out = s.fields(6)
    assert "current_u" not in out and "current_v" not in out
    assert ("sve",) not in asked  # ECMWF's own (tide-free) are never read
    assert s.extra_credits() == []
    # The ECMWF files still have room for currents.
    assert "current_u" in models.ECMWF.layers


def test_ecmwf_without_credentials_has_no_current_source(monkeypatch):
    from forecast_builder import ecmwf

    monkeypatch.delenv(copernicus.USER_VAR, raising=False)
    s = ecmwf.Source(RUN)
    assert s.currents is None and s.extra_credits() == []


def test_currents_count_the_times_they_served():
    c = copernicus.Currents(gfs.GRID, opener=lambda t: (field(0.1), field(0.1), LATS, LONS))
    c.at(dt.datetime(2026, 12, 10, 3))
    c.at(dt.datetime(2026, 12, 10, 6))
    assert c.times == 2
