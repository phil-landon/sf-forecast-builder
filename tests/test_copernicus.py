"""Copernicus Marine helpers (cmems.py) and the rule that the weather
models' files hold only their own data: no Copernicus currents in the
ECMWF or GFS files."""

import datetime as dt
import gzip

import numpy as np
import pytest

from forecast_builder import build, cmems, ecmwf, gfs, grid, models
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
    assert not cmems.configured({})
    assert not cmems.configured({cmems.USER_VAR: "a"})
    assert cmems.configured({cmems.USER_VAR: "a", cmems.PASSWORD_VAR: "b"})


def test_nearest_index_and_out_of_range():
    i = cmems.nearest_index(LATS, [-90.0, -80.4, 0.2, 90.0, 91.0])
    assert i.tolist() == [-1, 0, 80, 170, -1]


def test_to_grid_means_sea_points_and_wraps():
    v = field()
    v[90, 0] = 1.3  # 10 N, 180 W: one strong point
    g = grid.Grid.world(2.0)
    out = cmems.to_grid(v, LATS, LONS, g)
    assert out.shape == (g.rows, g.cols)
    r10 = g.points(100.0)  # row of 10 N
    # 180 W and 180 E (the repeated last column) see the same 3 x 3 box,
    # which wraps across the date line: (1.3 + 8 * 0.4) / 9
    assert out[r10, 0] == pytest.approx((1.3 + 8 * 0.4) / 9, abs=1e-5)
    assert out[r10, -1] == pytest.approx(out[r10, 0])
    assert np.isnan(out[0]).all()  # 90 S: the source stops at 80 S
    assert np.isnan(out[-1]).all()  # 90 N: all land
    assert out[g.points(50.0), 10] == pytest.approx(0.4)


def test_to_grid_on_a_fine_grid_keeps_the_nearest_point():
    # A narrow tidal channel: one strong point among weak ones keeps its
    # speed on a grid finer than 0.2 degrees, not averaged away.
    v = field()
    v[130, 180] = 2.0  # 50 N, 0 E
    g = grid.Grid(45, -5, 0.1, 101, 101)
    out = cmems.to_grid(v, LATS, LONS, g)
    assert out[g.points(5.0), g.points(5.0)] == pytest.approx(2.0)  # 50 N, 0 E
    assert out[g.points(5.0), g.points(4.0)] == pytest.approx(0.4)  # 50 N, 1 W


def test_weather_models_hold_no_currents():
    for spec in (models.ECMWF, models.GFS, models.ICON_EU, models.AROME):
        assert "current_u" not in spec.layers, spec.key
        assert not any("Copernicus" in c for c in spec.credits), spec.key
    # The sources take no currents either.
    assert not hasattr(ecmwf.Source(RUN), "currents")
    assert not hasattr(gfs.Source(RUN), "currents")


def test_global_currents_world_files(tmp_path):
    # The Copernicus global model's world files (the Currents map) carry
    # its currents, its credit and nothing else.
    g = grid.Grid.world(0.5)
    src = cmems.Source("cmems-glo", RUN, opener=lambda t: (field(0.5), field(-0.2), LATS, LONS),
                       log=lambda *_: None, g=g)
    index = build.build(str(tmp_path), src, RUN, list(range(7)), spec=models.CMEMS_GLO,
                        log=lambda *_: None, only_band=set(), only_coast=set())
    assert index["worldHours"] == [0, 6]
    with open(tmp_path / "main" / "world" / "r2" / "f006.sfwx.gz", "rb") as f:
        h, layers = unpack(gzip.decompress(f.read()))
    assert h["provider"] == "cmems-glo-map"
    assert set(layers) == {"current_u", "current_v"}
    assert np.nanmax(np.abs(layers["current_u"] - 0.5)) < 0.051
    assert any("GLOBAL_ANALYSISFORECAST_PHY_001_024" in c for c in h["credits"])
