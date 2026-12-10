import datetime as dt
import gzip
import json
import os

import numpy as np
import pytest

from forecast_builder import build, grid
from forecast_builder.sfwx import unpack

RUN = dt.datetime(2026, 12, 9, 12, tzinfo=dt.timezone.utc)


class FakeSource:
    """Wind u = latitude / 10 + hour, v = 2, waves 1.5 m from 270 and an
    ocean current 0.5 m/s east, except a land box (40-45 N, 10 W-0) where
    waves and currents are missing."""

    def __init__(self, missing_hours=()):
        self.grid = grid.GLOBAL
        lat = np.linspace(-90, 90, grid.ROWS, dtype=np.float32)[:, None]
        self.lat = np.repeat(lat, grid.COLS, axis=1)
        self.land = np.zeros((grid.ROWS, grid.COLS), bool)
        self.land[1300:1350, 1700:1800] = True
        self.missing_hours = set(missing_hours)

    def sea(self):
        return ~self.land

    def fields(self, hour):
        if hour in self.missing_hours:
            return {}
        waves = np.where(self.land, np.nan, 1.5).astype(np.float32)
        out = {"wind_u": self.lat / 10 + hour, "wind_v": np.full_like(self.lat, 2.0),
               "wave_height": waves, "wave_period": waves.copy(),
               "wave_from": np.where(self.land, np.nan, 270.0).astype(np.float32),
               "current_u": np.where(self.land, np.nan, 0.5).astype(np.float32),
               "current_v": np.where(self.land, np.nan, 0.0).astype(np.float32)}
        if hour:
            out["gust"] = np.full_like(self.lat, 9.0)
            out["rain"] = np.full_like(self.lat, 0.8)
        return out


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    hours = [0, 3, 6, 54]
    index = build.build(str(out), FakeSource(missing_hours={54}), RUN, hours,
                        only_band={"n40w010", "n50w005"}, only_coast={"n39w001", "n45w010"},
                        workers=2, log=lambda *_: None)
    return out, index


def read(path):
    with open(path, "rb") as f:
        return unpack(gzip.decompress(f.read()))


def test_forecast_hours():
    h = build.forecast_hours()
    assert h[:3] == [0, 3, 6] and 45 in h and 51 not in h and 54 in h
    assert h[-1] == 168 and len(h) == 37
    assert build.world_hours(h) == list(range(0, 169, 6))


def test_index(built):
    out, index = built
    assert index["run"] == "2026-12-09T12:00:00Z"
    assert index["hours"] == [0, 3, 6]  # 54 had no data, so it is dropped
    assert index["worldHours"] == [0, 6]
    assert index["bandTiles"] == ["n40w010", "n50w005"]
    with open(out / "main" / "ecmwf-0p1.json") as f:
        old = json.load(f)
    with open(out / "main" / "index.json") as f:
        assert json.load(f) == old  # same index under both names
    assert old["format"] == build.FORMAT and old["provider"] == "ecmwf-0p1"
    assert old["providers"] == {"world": "ecmwf-map", "band": "ecmwf-band", "coast": "ecmwf-coast"}
    assert old["bandStep"] == 0.5 and old["coastStep"] == 0.1 and old["coastVersions"] == {}
    with open(out / "main" / "coast.json") as f:
        assert json.load(f)["squares"] == ["n39w001", "n45w010"]
    assert "ECMWF" in index["credits"][0]


def test_band_tile_values_and_versions(built):
    out, _ = built
    h, layers = read(out / "main" / "band" / "n50w005.h168.sfwx.gz")
    assert h["hours"] == [0, 3, 6] and h["area"]["north"] == 55
    assert h["provider"] == "ecmwf-band"
    u = layers["wind_u"]
    assert u.shape == (3, 11, 11)
    assert u[0, 0, 0] == pytest.approx(5.0)  # 50 N / 10
    assert u[2, -1, 0] == pytest.approx(5.5 + 6)  # 55 N at hour 6
    assert np.isnan(layers["gust"][0]).all() and layers["gust"][1, 0, 0] == pytest.approx(9.0)
    assert layers["wave_from"][1, 0, 0] == 270
    # rain, in mm an hour, none at hour 0 (nothing has fallen yet)
    assert np.isnan(layers["rain"][0]).all() and layers["rain"][1, 0, 0] == pytest.approx(0.8)
    h48, _ = read(out / "main" / "band" / "n50w005.h48.sfwx.gz")
    assert h48["hours"] == [0, 3, 6]


def test_coast_square_full_detail_and_wave_fill(built):
    out, _ = built
    h, layers = read(out / "coast" / "coast" / "n39w001.sfwx.gz")
    assert layers["wind_u"].shape == (3, 11, 11)
    assert h["provider"] == "ecmwf-coast"
    assert h["area"] == {"key": "coast-n39w001", "name": "ECMWF 0.1 degree",
                         "south": 39, "north": 40, "west": -1, "east": 0}
    # its north edge (40.0 N) is land; waves there are filled from the sea
    assert not np.isnan(layers["wave_height"][1]).any()
    assert layers["wave_height"][1, -1, 3] == pytest.approx(1.5)
    # ocean currents are filled the same way
    assert layers["current_u"][1, -1, 3] == pytest.approx(0.5)
    assert layers["current_v"][1, -1, 3] == pytest.approx(0.0)


def test_band_tile_leaves_inland_waves_empty(built):
    out, _ = built
    _, layers = read(out / "main" / "band" / "n40w010.h168.sfwx.gz")
    waves = layers["wave_height"][1]
    assert waves[-1, 4] == pytest.approx(1.5)  # 45.0 N, sea
    assert np.isnan(waves[-2, 4])  # 44.5 N, land well away from the sea
    currents = layers["current_u"][1]
    assert currents[-1, 4] == pytest.approx(0.5)
    assert np.isnan(currents[-2, 4])


def test_world_files(built):
    out, _ = built
    h, layers = read(out / "main" / "world" / "r1" / "f006.sfwx.gz")
    assert h["hours"] == [6] and h["kind"] == "world" and h["provider"] == "ecmwf-map"
    assert layers["wind_v"].shape == (1, 181, 361)
    assert np.nanmax(np.abs(layers["wind_v"] - 2.0)) < 0.051
    h2, l2 = read(out / "main" / "world" / "r2" / "f000.sfwx.gz")
    assert l2["wind_u"].shape == (1, 91, 181) and "gust" not in l2
    # the world files carry the ocean currents too, in 0.1 m/s steps
    assert np.nanmax(np.abs(layers["current_u"] - 0.5)) < 0.051
    assert "current_v" in l2
    # and rain, except at hour 0
    assert np.nanmax(np.abs(layers["rain"] - 0.8)) < 0.051 and "rain" not in l2
    assert not os.path.exists(out / "main" / "world" / "r1" / "f003.sfwx.gz")


def test_no_data_at_all_fails(tmp_path):
    with pytest.raises(RuntimeError):
        build.build(str(tmp_path), FakeSource(missing_hours={0, 3}), RUN, [0, 3],
                    only_band={"n40w010"}, only_coast=set(), log=lambda *_: None)
