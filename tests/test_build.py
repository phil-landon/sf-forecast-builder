import datetime as dt
import gzip
import json
import os

import numpy as np
import pytest

from forecast_builder import build, grid, models
from forecast_builder.sfwx import unpack

RUN = dt.datetime(2026, 12, 9, 12, tzinfo=dt.timezone.utc)


class FakeSource:
    """Wind u = latitude / 10 + hour, v = 2, waves 1.5 m from 270 and an
    ocean current 0.5 m/s east, except a land box (40-45 N, 10 W-0) where
    waves and currents are missing."""

    def __init__(self, missing_hours=(), g=grid.GLOBAL):
        self.grid = g
        lat = np.linspace(-90, 90, g.rows, dtype=np.float32)[:, None]
        self.lat = np.repeat(lat, g.cols, axis=1)
        self.land = np.zeros((g.rows, g.cols), bool)
        r0, c0 = g.points(130), g.points(170)  # 40 N, 10 W
        self.land[r0:r0 + g.points(5), c0:c0 + g.points(10)] = True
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


QUARTER = grid.Grid.world(0.25)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """ECMWF's world files and band tiles from a 0.25 degree source; its
    coast squares (their own build) in "coast"."""
    out = tmp_path_factory.mktemp("out")
    hours = [0, 3, 6, 54]
    index = build.build(str(out), FakeSource(missing_hours={54}, g=QUARTER), RUN, hours,
                        only_band={"n40w010", "n50w005"}, workers=2, log=lambda *_: None)
    return out, index


@pytest.fixture(scope="module")
def built_coast(tmp_path_factory):
    out = tmp_path_factory.mktemp("coast")
    index = build.build(str(out), FakeSource(missing_hours={54}), RUN, [0, 3, 6, 54],
                        only_coast={"n39w001", "n45w010"}, spec=models.ECMWF_COAST,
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
    # ECMWF and GFS: 15 days, 69 times
    h15 = build.forecast_hours(360)
    assert h15[-1] == 360 and len(h15) == 69 and h15[:37] == h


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
    assert old["format"] == build.FORMAT and old["provider"] == "ecmwf-0p25"
    assert old["providers"] == {"world": "ecmwf-map", "band": "ecmwf-band"}
    assert old["bandStep"] == 0.5 and old["coastStep"] is None
    assert old["bandVersions"] == [48, 120, 168, 240, 360]
    assert old["coastHours"] == [] and old["coastFile"] is None
    assert set(old["averageBytes"]) >= {"band.h48", "band.h120", "band.h360"}
    assert not (out / "main" / "coast.json").exists()
    assert "tail" not in index  # a 12 UTC run reaches 15 days on its own
    assert "ECMWF" in index["credits"][0]


def test_coast_index(built_coast):
    out, index = built_coast
    assert index["provider"] == "ecmwf-0p1" and index["providers"] == {"coast": "ecmwf-coast"}
    assert index["coastStep"] == 0.1 and index["coastVersions"] == {}
    assert index["coastHours"] == [0, 3, 6] and index["bandTiles"] == []
    assert index["worldHours"] == [] and "coast" in index["averageBytes"]
    with open(out / "main" / "coast.json") as f:
        assert json.load(f) == {"run": "2026-12-09T12:00:00Z", "squares": ["n39w001", "n45w010"]}
    assert not (out / "main" / "band").exists() and not (out / "main" / "world").exists()


def test_band_tile_values_and_versions(built):
    out, _ = built
    h, layers = read(out / "main" / "band" / "n50w005.h168.sfwx.gz")
    assert h["hours"] == [0, 3, 6] and h["area"]["north"] == 55
    assert h["provider"] == "ecmwf-band"
    u = layers["wind_u"]
    assert u.shape == (3, 11, 11)  # 0.25 degree source, every 2nd point
    assert u[0, 0, 0] == pytest.approx(5.0)  # 50 N / 10
    assert u[2, -1, 0] == pytest.approx(5.5 + 6)  # 55 N at hour 6
    assert np.isnan(layers["gust"][0]).all() and layers["gust"][1, 0, 0] == pytest.approx(9.0)
    assert layers["wave_from"][1, 0, 0] == 270
    # rain, in mm an hour, none at hour 0 (nothing has fallen yet)
    assert np.isnan(layers["rain"][0]).all() and layers["rain"][1, 0, 0] == pytest.approx(0.8)
    h48, _ = read(out / "main" / "band" / "n50w005.h48.sfwx.gz")
    assert h48["hours"] == [0, 3, 6]
    for v in (120, 240, 360):
        assert os.path.exists(out / "main" / "band" / ("n50w005.h%d.sfwx.gz" % v))


LONG_HOURS = [0, 48, 54, 120, 126, 168, 174, 240, 246, 360]


@pytest.fixture(scope="module")
def built_long(tmp_path_factory):
    """A 15-day run, thinned to a few times either side of each version's end."""
    out = tmp_path_factory.mktemp("long")
    index = build.build(str(out), FakeSource(g=QUARTER), RUN, LONG_HOURS,
                        only_band={"n50w005"}, world=False, workers=2, log=lambda *_: None)
    return out, index


@pytest.fixture(scope="module")
def built_long_coast(tmp_path_factory):
    out = tmp_path_factory.mktemp("longcoast")
    index = build.build(str(out), FakeSource(), RUN, LONG_HOURS, only_coast={"n39w001"},
                        spec=models.ECMWF_COAST, workers=2, log=lambda *_: None)
    return out, index


def test_fifteen_day_band_versions_each_stop_at_their_end(built_long):
    out, index = built_long
    assert index["hours"][-1] == 360
    for v in (48, 120, 168, 240, 360):
        h, layers = read(out / "main" / "band" / ("n50w005.h%d.sfwx.gz" % v))
        assert h["hours"][-1] == v and all(x <= v for x in h["hours"])
        assert layers["wind_u"].shape[0] == len(h["hours"])
    h, _ = read(out / "main" / "band" / "n50w005.h360.sfwx.gz")
    assert h["hours"] == [0, 48, 54, 120, 126, 168, 174, 240, 246, 360]


def test_ecmwf_coast_squares_stop_at_seven_days(built_long_coast):
    out, index = built_long_coast
    h, layers = read(out / "coast" / "coast" / "n39w001.sfwx.gz")
    assert h["hours"] == [0, 48, 54, 120, 126, 168]
    assert layers["wind_u"].shape[0] == 6
    assert index["coastHours"] == h["hours"]


def test_coast_square_full_detail_and_wave_fill(built_coast):
    out, _ = built_coast
    h, layers = read(out / "coast" / "coast" / "n39w001.sfwx.gz")
    assert layers["wind_u"].shape == (3, 11, 11)
    assert h["provider"] == "ecmwf-coast"
    assert h["area"] == {"key": "coast-n39w001", "name": "ECMWF 0.1 degree",
                         "south": 39, "north": 40, "west": -1, "east": 0}
    # its north edge (40.0 N) is land; waves there are filled from the sea
    assert not np.isnan(layers["wave_height"][1]).any()
    assert layers["wave_height"][1, -1, 3] == pytest.approx(1.5)
    # ECMWF's files hold only ECMWF's data: no currents, even when a
    # source offers them (Copernicus's have files of their own, cmems.py)
    assert "current_u" not in layers and "current_v" not in layers


def test_band_tile_leaves_inland_waves_empty(built):
    out, _ = built
    _, layers = read(out / "main" / "band" / "n40w010.h168.sfwx.gz")
    waves = layers["wave_height"][1]
    assert waves[-1, 4] == pytest.approx(1.5)  # 45.0 N, sea
    assert np.isnan(waves[-2, 4])  # 44.5 N, land well away from the sea
    assert "current_u" not in layers


def test_world_files(built):
    out, _ = built
    h, layers = read(out / "main" / "world" / "r1" / "f006.sfwx.gz")
    assert h["hours"] == [6] and h["kind"] == "world" and h["provider"] == "ecmwf-map"
    assert layers["wind_v"].shape == (1, 181, 361)
    assert np.nanmax(np.abs(layers["wind_v"] - 2.0)) < 0.051
    h2, l2 = read(out / "main" / "world" / "r2" / "f000.sfwx.gz")
    assert l2["wind_u"].shape == (1, 91, 181) and "gust" not in l2
    assert "current_u" not in layers and "current_u" not in l2
    # and rain, except at hour 0
    assert np.nanmax(np.abs(layers["rain"] - 0.8)) < 0.051 and "rain" not in l2
    assert not os.path.exists(out / "main" / "world" / "r1" / "f003.sfwx.gz")


def test_no_data_at_all_fails(tmp_path):
    with pytest.raises(RuntimeError):
        build.build(str(tmp_path), FakeSource(missing_hours={0, 3}), RUN, [0, 3],
                    only_band={"n40w010"}, only_coast=set(), log=lambda *_: None)


class TailSource(FakeSource):
    """A 06 UTC run whose hours after 144 come from the run before."""

    def tail_info(self, hours):
        later = [h for h in hours if h > 144]
        return {"run": "2026-12-09T00:00:00Z", "fromHour": later[0]} if later else None


def test_tail_is_in_the_index_and_the_later_files(tmp_path):
    run = RUN.replace(hour=6)
    index = build.build(str(tmp_path), TailSource(g=QUARTER), run, [0, 48, 144, 150, 360],
                        only_band={"n50w005"}, workers=1, log=lambda *_: None)
    assert index["run"] == "2026-12-09T06:00:00Z"
    assert index["tail"] == {"run": "2026-12-09T00:00:00Z", "fromHour": 150}
    h48, _ = read(tmp_path / "main" / "band" / "n50w005.h48.sfwx.gz")
    h360, _ = read(tmp_path / "main" / "band" / "n50w005.h360.sfwx.gz")
    assert len(h48["notes"]) == 1  # all its own
    assert "From hour 150" in h360["notes"][-1] and "2026-12-09T00:00:00Z" in h360["notes"][-1]
    w0, _ = read(tmp_path / "main" / "world" / "r2" / "f000.sfwx.gz")
    w360, _ = read(tmp_path / "main" / "world" / "r2" / "f360.sfwx.gz")
    assert len(w0["notes"]) == 1 and "From hour 150" in w360["notes"][-1]
