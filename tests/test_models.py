"""GFS, ICON-EU and AROME: the same kinds of file as ECMWF on their own
grids. Made-up fields and GRIB messages, so no network is needed."""

import datetime as dt
import gzip
import json

import numpy as np
import pytest

from forecast_builder import arome, build, gfs, grid, models
from forecast_builder.sfwx import unpack

RUN = dt.datetime(2026, 12, 10, 0, tzinfo=dt.timezone.utc)


def read(path):
    with open(path, "rb") as f:
        return unpack(gzip.decompress(f.read()))


def quiet(*_):
    pass


# ------------------------------------------------------------------ grids

def test_world_grid_sizes():
    assert (gfs.GRID.rows, gfs.GRID.cols) == (721, 1441)
    assert (grid.GLOBAL.rows, grid.GLOBAL.cols) == (1801, 3601)


def test_regional_grid_rc_covers_and_cut():
    g = grid.Grid(29.5, -23.5, 0.0625, 657, 1377)
    assert g.north == 70.5 and g.east == 62.5
    assert g.rc(30, -23) == (8, 8)
    assert g.covers(50, -2, 1) and g.covers(69, 61, 1)
    assert not g.covers(70, 0, 1)  # 70-71 N: north of 70.5
    assert not g.covers(29, 0, 1) and not g.covers(50, -24, 1)
    cube = np.arange(657 * 1377).reshape(1, 657, 1377)
    c = g.cut(cube, 50, -2, 1)
    assert c.shape == (1, 17, 17)
    assert c[0, 0, 0] == cube[0, 328, 344]
    with pytest.raises(ValueError):
        g.rc(50.01, 0)


def test_parse_square_reverses_square_name():
    for lat, lon in ((50, -5), (-35, 170), (0, 0), (-1, -1)):
        assert grid.parse_square(grid.square_name(lat, lon)) == (lat, lon)


def test_listed_coast_squares_cut_to_the_grid(tmp_path):
    p = tmp_path / "list.txt"
    p.write_text("# comment\nn50w002\nn20w002\nn70e000\nn37w012\nn38w012\n")
    g = grid.Grid(37.5, -12, 0.025, 717, 1121)  # AROME's area
    assert [n for n, _, _ in models.listed_coast_squares(g, str(p))] == ["n50w002", "n38w012"]


def test_shipped_coast_list_matches_ecmwf_count():
    with open(models.COAST_LIST) as f:
        names = [x.strip() for x in f if x.strip() and not x.startswith("#")]
    assert len(names) == len(set(names)) > 10000
    assert "n50w002" in names  # the Solent's square


def test_hours_per_model():
    assert models.GFS.hours() == models.ECMWF.hours() == models.forecast_hours(360)
    assert models.ECMWF_COAST.coast_max_hours == 168 and models.GFS.max_hours == 360
    assert models.ECMWF.coast is None and models.ECMWF_COAST.band_stride is None
    assert models.ECMWF_COAST.providers == {"coast": "ecmwf-coast"}
    assert models.ECMWF_RESOLUTION == {"ecmwf": "0p25", "ecmwf-coast": "0p1"}
    assert models.ICON_EU.coast_max_hours == 120
    # Copernicus forecasts as far as each reaches
    assert models.CMEMS_GLO.hours()[-1] == 240 and models.CMEMS_IBI.hours()[-1] == 240
    assert models.CMEMS_NWS.hours()[-1] == 168 and models.CMEMS_MED.hours()[-1] == 120
    assert build.band_versions_for(models.CMEMS_GLO) == (48, 120, 168, 240)
    assert build.band_versions_for(models.GFS) == (48, 120, 168, 240, 360)
    assert models.ICON_EU.hours()[-1] == 120 and 51 not in models.ICON_EU.hours()
    assert models.AROME.hours() == list(range(49))
    assert models.AROME.common(list(range(49))) == list(range(0, 49, 3))
    assert models.AROME.hours(6) == list(range(7))


def test_providers_per_kind():
    assert models.GFS.providers == {"world": "gfs-map", "band": "gfs-band"}
    assert models.ICON_EU.providers == {"coast": "icon-coast"}
    assert models.AROME.providers == {"coast": "arome-coast"}


# ------------------------------------------------------------------ GFS

class FakeGfs:
    """0.25 degree world: wind u = latitude / 10, land at 40-45 N 10 W-0."""

    def __init__(self):
        self.grid = gfs.GRID
        lat = np.linspace(-90, 90, 721, dtype=np.float32)[:, None]
        self.lat = np.repeat(lat, 1441, axis=1)
        self.land = np.zeros((721, 1441), bool)
        self.land[520:540, 680:720] = True

    def sea(self):
        return ~self.land

    def fields(self, hour):
        waves = np.where(self.land, np.nan, 2.0).astype(np.float32)
        return {"wind_u": self.lat / 10, "wind_v": np.full_like(self.lat, -3.0),
                "gust": np.full_like(self.lat, 12.0), "wave_height": waves,
                "wave_period": waves.copy(), "wave_from": np.where(self.land, np.nan, 90.0),
                "rain": np.full_like(self.lat, 1.5)}


@pytest.fixture(scope="module")
def gfs_built(tmp_path_factory):
    out = tmp_path_factory.mktemp("gfs")
    index = build.build(str(out), FakeGfs(), RUN, [0, 3, 6, 54], spec=models.GFS,
                        only_band={"n50w005"}, workers=2, log=quiet)
    return out, index


def test_gfs_band_tile_is_half_degree(gfs_built):
    out, index = gfs_built
    h, layers = read(out / "main" / "band" / "n50w005.h168.sfwx.gz")
    assert h["provider"] == "gfs-band" and h["model"] == "GFS" and h["kind"] == "band"
    assert h["hours"] == [0, 3, 6, 54]
    assert layers["wind_u"].shape == (4, 11, 11)
    assert layers["wind_u"][0, 0, 0] == pytest.approx(5.0)
    assert layers["gust"][0, 0, 0] == pytest.approx(12.0)  # GFS gusts exist at hour 0
    assert layers["wave_from"][0, 0, 0] == 90
    assert layers["rain"][1, 0, 0] == pytest.approx(1.5)
    assert h["layers"][[e["name"] for e in h["layers"]].index("rain")]["units"] == "mm/h"
    h48, _ = read(out / "main" / "band" / "n50w005.h48.sfwx.gz")
    assert h48["hours"] == [0, 3, 6]
    assert "NOAA does not endorse" in h["credits"][0]


def test_gfs_world_files_and_index(gfs_built):
    out, index = gfs_built
    h, layers = read(out / "main" / "world" / "r1" / "f054.sfwx.gz")
    assert h["provider"] == "gfs-map" and layers["wind_v"].shape == (1, 181, 361)
    assert np.nanmax(np.abs(layers["wind_v"] + 3.0)) < 0.26
    assert np.nanmax(np.abs(layers["rain"] - 1.5)) < 0.06  # rain kept on the world map
    assert read(out / "main" / "world" / "r2" / "f000.sfwx.gz")[1]["wind_u"].shape == (1, 91, 181)
    with open(out / "main" / "index.json") as f:
        on_disk = json.load(f)
    assert on_disk == index
    assert index["provider"] == "gfs" and index["bandTiles"] == ["n50w005"]
    assert index["bandStep"] == 0.5 and index["coastStep"] is None and index["coastFile"] is None
    assert index["worldHours"] == [0, 6, 54]
    assert not (out / "main" / "coast.json").exists() and not (out / "coast").exists()
    assert not (out / "main" / "ecmwf-0p1.json").exists()


# ---------------------------------------------------------- ICON-EU

class FakeRegional:
    """Wind u = longitude on [g]; nothing west of [data_west]."""

    def __init__(self, g, data_west=None):
        self.grid = g
        lon = (g.lon0 + np.arange(g.cols) * g.step).astype(np.float32)[None, :]
        self.lon = np.repeat(lon, g.rows, axis=0)
        if data_west is not None:
            self.lon[:, :g.rc(g.lat0, data_west)[1]] = np.nan
        self.calls = []

    def fields(self, hour):
        self.calls.append(hour)
        out = {"wind_u": self.lon + 0, "wind_v": self.lon * 0 + 1.0 + hour}
        if hour:
            out["gust"] = np.full_like(self.lon, 8.0)
        return out


def test_icon_coast_squares(tmp_path):
    lst = tmp_path / "list.txt"
    lst.write_text("n50w002\nn60e010\nn45w020\nn75e000\n")
    g = grid.Grid(29.5, -23.5, 0.0625, 657, 1377)
    hours = models.ICON_EU.hours(54)
    index = build.build(str(tmp_path / "out"), FakeRegional(g, data_west=-15), RUN, hours,
                        spec=models.ICON_EU, coast_list=str(lst), coast_base="../coast/",
                        workers=2, log=quiet)
    # n75e000 is outside the grid; n45w020 is inside it but has no data
    assert index["provider"] == "icon-eu" and index["coastStep"] == 0.0625
    assert index["coastBase"] == "../coast/" and index["bandTiles"] == []
    assert index["worldDegrees"] == [] and index["providers"] == {"coast": "icon-coast"}
    assert index["hours"] == hours and index["coastVersions"] == {}
    with open(tmp_path / "out" / "main" / "coast.json") as f:
        assert json.load(f)["squares"] == ["n50w002", "n60e010"]
    h, layers = read(tmp_path / "out" / "coast" / "coast" / "n50w002.sfwx.gz")
    assert h["provider"] == "icon-coast" and h["area"]["name"] == "ICON-EU 0.0625 degree"
    assert layers["wind_u"].shape == (len(hours), 17, 17)
    assert layers["wind_u"][0, 0, 0] == pytest.approx(-2.0)
    assert layers["wind_u"][0, 0, 8] == pytest.approx(-1.5)
    assert set(layers) == {"wind_u", "wind_v", "gust"}
    assert np.isnan(layers["gust"][0]).all() and layers["gust"][1, 0, 0] == pytest.approx(8.0)
    assert not (tmp_path / "out" / "main" / "world").exists()


# ------------------------------------------------------------ AROME

def test_arome_coast_squares_common_and_hourly(tmp_path):
    lst = tmp_path / "list.txt"
    lst.write_text("n50w002\n")
    g = grid.Grid(37.5, -12, 0.025, 717, 1121)
    hours = models.AROME.hours(7)
    index = build.build(str(tmp_path / "out"), FakeRegional(g), RUN, hours,
                        spec=models.AROME, coast_list=str(lst), workers=2, log=quiet)
    assert index["hours"] == [0, 3, 6]
    assert index["coastVersions"] == {"s1": list(range(8))}
    assert set(index["averageBytes"]) == {"coast", "coast.s1"}
    h, layers = read(tmp_path / "out" / "coast" / "coast" / "n50w002.sfwx.gz")
    assert h["hours"] == [0, 3, 6] and layers["wind_u"].shape == (3, 41, 41)
    assert h["provider"] == "arome-coast" and "Licence Ouverte" in h["credits"][0]
    h1, l1 = read(tmp_path / "out" / "coast" / "coast" / "n50w002.s1.sfwx.gz")
    assert h1["hours"] == list(range(8))
    assert l1["wind_v"][7, 0, 0] == pytest.approx(8.0)
    assert l1["wind_u"][0, 0, 40] == pytest.approx(-1.0)


def grib(prod, hour, values, lat_north=55.4, lon_west=348.0, step=0.025):
    """One GRIB2 message (north row first, as AROME writes them)."""
    import eccodes
    d, cat, num, surf, level = prod
    nj, ni = values.shape
    g = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        for k, v in [("discipline", d), ("parameterCategory", cat), ("parameterNumber", num),
                     ("typeOfFirstFixedSurface", surf), ("scaleFactorOfFirstFixedSurface", 0),
                     ("scaledValueOfFirstFixedSurface", int(level)), ("Ni", ni), ("Nj", nj),
                     ("latitudeOfFirstGridPointInDegrees", lat_north),
                     ("longitudeOfFirstGridPointInDegrees", lon_west),
                     ("latitudeOfLastGridPointInDegrees", lat_north - (nj - 1) * step),
                     ("longitudeOfLastGridPointInDegrees", lon_west + (ni - 1) * step),
                     ("iDirectionIncrementInDegrees", step), ("jDirectionIncrementInDegrees", step),
                     ("jScansPositively", 0), ("forecastTime", hour)]:
            eccodes.codes_set(g, k, v)
        eccodes.codes_set_values(g, values.astype(float).ravel())
        return eccodes.codes_get_message(g)
    finally:
        eccodes.codes_release(g)


class FakeServer:
    """Range reads from files held in memory (None for missing files)."""

    def __init__(self, files):
        self.files = files
        self.reads = 0

    def __call__(self, address, byte_range=None, tries=4):
        self.reads += 1
        data = self.files.get(address)
        if data is None:
            return None
        a, b = byte_range
        return data[a:] if b is None else data[a:b + 1]


def test_arome_reads_grouped_files_and_joins_gust_parts():
    vals = np.arange(12, dtype=float).reshape(3, 4)  # north row first
    other = (0, 0, 0, 103, 2.0)  # a temperature message, skipped
    body = b""
    for hour in range(0, 7):
        body += grib(other, hour, vals)
        body += grib(arome.WANTED["wind_u"], hour, vals + hour)
        body += grib(arome.WANTED["wind_v"], hour, vals * 0 + 1)
        if hour:
            body += grib(arome.WANTED["gust_u"], hour, vals * 0 + 3)
            body += grib(arome.WANTED["gust_v"], hour, vals * 0 + 4)
    server = FakeServer({arome.group_url(RUN, 0, 6): body})
    src = arome.Source(RUN, read=server)
    assert src.layout() == "grouped"
    src.prefetch([0, 3, 9])  # 9's group is missing: no error
    f3 = src.fields(3)
    assert set(f3) == {"wind_u", "wind_v", "gust"}
    assert src.grid.same_as(grid.Grid(55.35, -12.0, 0.025, 3, 4))
    np.testing.assert_allclose(f3["wind_u"][0], [11, 12, 13, 14])  # south row first
    np.testing.assert_allclose(f3["gust"], 5.0, atol=1e-3)
    reads = server.reads
    assert set(src.fields(0)) == {"wind_u", "wind_v"}
    assert server.reads == reads  # the group was read once
    assert src.fields(9) == {}  # its group isn't there


def test_arome_reads_hourly_files_first():
    vals = np.ones((2, 2))
    files = {arome.hour_url(RUN, h): grib(arome.WANTED["wind_u"], h, vals * h)
             + grib(arome.WANTED["gust"], h, vals * 7) for h in range(3)}
    src = arome.Source(RUN, read=FakeServer(files))
    assert src.layout() == "hourly"
    f = src.fields(2)
    assert f["wind_u"][0, 0] == pytest.approx(2.0) and f["gust"][0, 0] == pytest.approx(7.0)


def test_arome_urls_and_missing_run():
    assert arome.hour_url(RUN, 6).endswith(
        "/2026-12-10T00:00:00Z/arome/0025/SP1/arome__0025__SP1__06H__2026-12-10T00:00:00Z.grib2")
    assert arome.group_url(RUN, 7, 12).endswith("arome__0025__SP1__07H12H__2026-12-10T00:00:00Z.grib2")
    assert arome.group_of(51) == (49, 51) and arome.group_of(52) is None
    src = arome.Source(RUN, read=FakeServer({}))
    assert src.layout() is None and src.fields(0) == {}
    now = dt.datetime(2026, 12, 10, 8, tzinfo=dt.timezone.utc)
    ready = {arome.group_url(RUN, 31, 36): b"GRIB"}
    assert arome.latest_run(48, now, FakeServer(ready)) == RUN


# -------------------------------------------------------------- GFS files

def test_gfs_idx_and_urls():
    text = ("1:0:d=2026121000:UGRD:10 m above ground:6 hour fcst:\n"
            "2:500:d=2026121000:VGRD:10 m above ground:6 hour fcst:\n"
            "3:900:d=2026121000:GUST:surface:6 hour fcst:\n")
    assert gfs.read_idx(text) == {"UGRD:10 m above ground": (0, 499),
                                  "VGRD:10 m above ground": (500, 899),
                                  "GUST:surface": (900, None)}
    assert gfs.url(RUN, "atmos", 6).endswith("/gfs.20261210/00/atmos/gfs.t00z.pgrb2.0p25.f006")
    assert gfs.url(RUN, "wave", 168).endswith(
        "/gfs.20261210/00/wave/gridded/gfswave.t00z.global.0p25.f168.grib2")


def test_gfs_latest_run_steps_back():
    now = dt.datetime(2026, 12, 10, 5, tzinfo=dt.timezone.utc)
    ready = dt.datetime(2026, 12, 9, 18, tzinfo=dt.timezone.utc)
    assert gfs.latest_run(168, now, lambda r, k, h: r == ready) == ready


def test_gfs_idx_ranges_tell_rain_totals_apart():
    text = ("595:100:d=2026120912:PRATE:surface:6-9 hour ave fcst:\n"
            "596:200:d=2026120912:APCP:surface:6-9 hour acc fcst:\n"
            "597:300:d=2026120912:APCP:surface:0-9 hour acc fcst:\n"
            "598:400:d=2026120912:CSNOW:surface:9 hour fcst:\n")
    spans = gfs.read_idx_ranges(text)
    assert spans["APCP:surface:6-9 hour acc fcst"] == (200, 299)
    assert spans[gfs.RAIN_TOTAL[1] % 9] == (300, 399)
    assert gfs.read_idx(text)["APCP:surface"] == (200, 299)  # why the range is needed
    assert gfs.rain_total_span(spans, 9) == (300, 399)


def test_gfs_rain_totals_in_whole_days():
    # GFS writes a whole number of days in days: "0-1 day" at 24 hours,
    # "0-15 day" at 360. Without this, rain went missing at every 24 hours.
    text = ("596:200:d=2026121006:APCP:surface:18-24 hour acc fcst:\n"
            "597:300:d=2026121006:APCP:surface:0-1 day acc fcst:\n"
            "598:400:d=2026121006:CSNOW:surface:24 hour fcst:\n")
    assert gfs.rain_total_span(gfs.read_idx_ranges(text), 24) == (300, 399)
    text = ("596:200:d=2026121006:APCP:surface:354-360 hour acc fcst:\n"
            "597:300:d=2026121006:APCP:surface:0-15 day acc fcst:\n"
            "598:400:d=2026121006:CSNOW:surface:360 hour fcst:\n")
    assert gfs.rain_total_span(gfs.read_idx_ranges(text), 360) == (300, 399)
    text = "597:300:d=2026121006:APCP:surface:0-246 hour acc fcst:\n598:400:d=x:A:b:c:\n"
    assert gfs.rain_total_span(gfs.read_idx_ranges(text), 246) == (300, 399)


class RainGfs(gfs.Source):
    """GFS source whose rain totals are made up: 2 mm an hour since the start."""

    def __init__(self):
        super().__init__(RUN)
        self.asked = []

    def _idx(self, kind, hour):
        return None

    def rain_total(self, hour):
        self.asked.append(hour)
        return np.full((gfs.GRID.rows, gfs.GRID.cols), 2.0 * hour, np.float32)


def test_gfs_rain_is_the_average_since_the_previous_time():
    s = RainGfs()
    assert s.rain(0) is None
    assert float(s.rain(3)[0, 0]) == pytest.approx(2.0)
    assert float(s.rain(54)[0, 0]) == pytest.approx(2.0)
    assert s.asked[-2:] == [54, 48]  # 6-hourly after 48 hours


# -------------------------------------------------------------- rain

def test_previous_hour_follows_forecast_hours():
    hours = models.forecast_hours()
    assert models.previous_hour(0) is None
    for before, now in zip(hours, hours[1:]):
        assert models.previous_hour(now) == before


def test_rain_rate_never_negative():
    now = np.array([3.0, 5.0, 1.0], np.float32)
    before = np.array([0.0, 5.0, 1.02], np.float32)
    assert models.rain_rate(now, before, 3).tolist() == pytest.approx([1.0, 0.0, 0.0])
