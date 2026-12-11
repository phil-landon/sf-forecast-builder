"""Traffic density builder (ais_builder), with small made-up GeoTIFFs."""

import gzip
import json
import zipfile

import numpy as np
import pytest

from ais_builder import build, grid, sfais, sources


def test_encode_round_trip_within_two_percent():
    hours = np.array([0.0, 0.0005, 0.001, 0.3, 2.0, 10.0, 150.0, 600.0, 4.3e6])
    levels = sfais.encode(hours)
    assert levels.dtype == np.uint16
    assert levels[0] == 0 and levels[1] == 0 and levels[2] == 1
    back = sfais.decode(levels)
    for h, b in zip(hours[2:], back[2:]):
        assert b == pytest.approx(h, rel=0.02)


def test_encode_clips_and_ignores_missing():
    levels = sfais.encode(np.array([np.nan, -3.0, np.inf]))
    assert list(levels) == [0, 0, sfais.LEVELS - 1]


def test_pack_and_unpack():
    g = np.arange(12, dtype="u1").reshape(3, 4)
    data = sfais.pack({"north": 55, "west": -5, "step": 0.01, "source": "x"}, g)
    assert data[:2] == b"\x1f\x8b"
    h, back = sfais.unpack(data)
    assert h["rows"] == 3 and h["cols"] == 4 and h["source"] == "x"
    np.testing.assert_array_equal(back, g)
    # Not gzipped works too.
    h2, back2 = sfais.unpack(gzip.decompress(data))
    np.testing.assert_array_equal(back2, g)


def test_pack_checks_its_input():
    with pytest.raises(ValueError):
        sfais.pack({"north": 0, "west": 0, "step": 1}, np.zeros((2, 2), "f4"))
    with pytest.raises(ValueError):
        sfais.pack({"north": 0, "step": 1}, np.zeros((2, 2), "u1"))
    with pytest.raises(ValueError):
        sfais.unpack(b"nope" + bytes(20))


def test_tile_names_and_bands():
    assert grid.tile_name(50, -5) == "n50w005"
    assert grid.tile_name(-35, 15) == "s35e015"
    assert grid.band_norths((49, -1, 51, 1)) == [55, 50]
    assert grid.tile_wests((49, -1, 51, 1)) == [-5, 0]


def test_cutter_keeps_only_busy_tiles_and_the_world_max():
    c = grid.Cutter({"source": "x"})
    band = np.zeros((grid.TILE_CELLS, grid.BAND_COLS), "f4")
    # One busy square at 52.5 N 1.235 E.
    band[250, round((1.235 + 180) / grid.STEP)] = 40.0
    c.add_band(55, band)
    assert c.tiles == {}  # nothing is cut until every band is ranked
    c.finish()
    assert list(c.tiles) == ["n50e000"]
    h, levels = sfais.unpack(c.tiles["n50e000"])
    assert (h["north"], h["west"], h["kind"]) == (55, 0, "tile")
    # The only square with traffic is the busiest: index 100.
    assert levels.shape == (500, 500) and levels.max() == 100
    wh, world = sfais.unpack(c.world_file())
    assert world.shape == (900, 1800) and world.max() == levels.max()
    r, col = np.argwhere(world == world.max())[0]
    assert (r, col) == (int((90 - 52.5) / 0.2), int((1.235 + 180) / 0.2))
    assert c.percentile(50) == pytest.approx(40, rel=0.05)


def test_index_ranks_each_square_against_its_own_source():
    # 100 squares from 0.1 to 1000 hours (log spaced), the rest empty.
    hours = np.logspace(-1, 3, 100)
    c = grid.Cutter({"source": "x"})
    band = np.zeros((grid.TILE_CELLS, grid.BAND_COLS), "f4")
    band[0, :100] = hours
    c.add_band(55, band)
    c.finish()
    _, levels = sfais.unpack(c.tiles["n50w180"])
    index = levels[0, :100].astype(int)
    assert (np.diff(index) >= 0).all() and index[0] >= 1 and index[-1] == 100
    assert abs(int(index[49]) - 50) <= 2 and abs(int(index[79]) - 80) <= 2
    assert (levels[1:] == 0).all() and (levels[0, 100:] == 0).all()
    # The same ranking from a source counted in other units (x 1e5).
    c2 = grid.Cutter({"source": "y"})
    c2.add_band(55, band * 1e5)
    c2.finish()
    assert c2.index_for_hours(float(hours[79]) * 1e5) == c.index_for_hours(float(hours[79]))
    _, levels2 = sfais.unpack(c2.tiles["n50w180"])
    assert (levels2 == levels).all()


def test_rank_table():
    counts = np.zeros(sfais.LEVELS, "i8")
    counts[0] = 999  # empty squares don't count
    counts[[10, 20, 30, 40]] = 25
    t = sfais.rank_table(counts)
    assert t[0] == 0 and list(t[[10, 20, 30, 40]]) == [25, 50, 75, 100]
    assert t[5] == 1 and t[15] == 25 and t[-1] == 100
    assert (sfais.rank_table(np.zeros(sfais.LEVELS, "i8")) == 0).all()


def test_pick_year_prefers_newest_complete_year():
    names = ["a/vd_2022.tif", "a/vd_2023.tif", "a/vd_2024.tif", "readme.txt"]
    assert sources.pick_year(names) == ("a/vd_2023.tif", 2023)
    assert sources.pick_year(names + ["a/vd_2025.tif"])[1] == 2025
    assert sources.pick_year(["x_2024.tif"])[1] == 2024
    with pytest.raises(ValueError):
        sources.pick_year(["readme.txt"])


rasterio = pytest.importorskip("rasterio")


def _zip_tif(tmp_path, name, arr, crs, transform, nodata=None):
    from rasterio.transform import Affine  # noqa: F401

    tif = tmp_path / name
    with rasterio.open(
        tif, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0], count=1,
        dtype=arr.dtype, crs=crs, transform=transform, nodata=nodata,
    ) as d:
        d.write(arr, 1)
    z = tmp_path / (name + ".zip")
    with zipfile.ZipFile(z, "w") as f:
        f.write(tif, f"folder/{name}")
    return z


def test_worldbank_counts_become_hours_per_km2_per_month(tmp_path):
    from rasterio.transform import from_origin

    # 0.005 degree counts over 50.5-50 N, 1 W-0: a lane along 50.25 N.
    arr = np.zeros((100, 200), "f4")
    arr[50, :] = 10000.0
    arr[0, 0] = -1  # nodata
    z = _zip_tif(tmp_path, "shipdensity_global.tif", arr, "EPSG:4326",
                 from_origin(-1, 50.5, 0.005, 0.005), nodata=-1)
    src = sources.open_worldbank(tmp_path, z)
    out = tmp_path / "out"
    index = build.build(src, out)
    assert index["tiles"] == ["n50w005"] and index["source"] == "worldbank"
    _, levels = sfais.unpack((out / "ais/tiles/n50w005.sfais.gz").read_bytes())
    # Kept on the World Bank's own 0.005 degree grid: 1000 x 1000 a tile,
    # and the 50.245-50.25 N row holds the whole 10000 counts.
    h, _ = sfais.unpack((out / "ais/tiles/n50w005.sfais.gz").read_bytes())
    assert h["step"] == 0.005 and levels.shape == (1000, 1000)
    assert index["step"] == 0.005
    expected = 10000 / ((0.005 * 111.32) ** 2 * np.cos(np.radians(50.2475)) * 74)
    assert index["hoursAtIndex"]["99"] == pytest.approx(expected, rel=0.03)
    assert levels[950].max() == 100 and (levels[950, 800:] > 0).all()
    assert levels[:949].max() == 0 and levels[951:].max() == 0  # one row only
    # West of the data (GDAL's average lets column 799 touch the edge).
    assert np.flatnonzero(levels[950]).min() >= 799
    assert json.loads((out / "run.json").read_text())["period"] == "2015-01/2021-02"
    assert (out / "ais/world.sfais.gz").exists()


def test_emodnet_reprojects_from_the_european_grid(tmp_path):
    from rasterio.transform import from_origin

    # 1 km squares in EPSG:3035 round 3,500,000 E 3,000,000 N (about
    # 50.5 N, 0.4 W), a value of 5 hours everywhere.
    arr = np.full((20, 20), 5.0, "f4")
    z = _zip_tif(tmp_path, "vesseldensity_all_2023.tif", arr, "EPSG:3035",
                 from_origin(3_490_000, 3_010_000, 1000, 1000))
    src = sources.open_emodnet(tmp_path, z)
    assert src.period == "2023"
    s, w, n, e = src.bounds()
    assert 49 < s < n < 51 and -2 < w < e < 1
    out = tmp_path / "out"
    index = build.build(src, out)
    assert set(index["tiles"]) <= {"n45w005", "n45e000", "n50w005", "n50e000"}
    assert index["hoursAtIndex"]["50"] == pytest.approx(5.0, rel=0.05)
    assert index["units"].startswith("index 0-100")
    for t in index["tiles"]:
        lv = sfais.unpack((out / f"ais/tiles/{t}.sfais.gz").read_bytes())[1]
        assert lv.max() <= 100
