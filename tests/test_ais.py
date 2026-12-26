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


def test_pick_year_can_be_held_to_the_years_both_files_have():
    names = ["s_2022.tif", "s_2023.tif"]
    assert sources.pick_year(names, among={2022}) == ("s_2022.tif", 2022)
    with pytest.raises(ValueError):
        sources.pick_year(names, among=set())


def test_leisure_files_are_found_by_name():
    record = {"Resources": [
        {"name": "Ship Density - Leisure", "distribution": {"x": 1},
         "url": "https://example.invalid/a/leisure_boats.zip?v=1"},
        {"name": "Ship Density - Global", "url": "https://example.invalid/a/all.zip"},
        {"name": "Leisure notes", "url": "https://example.invalid/a/notes.pdf"},
    ]}
    links = sources.file_links(record)
    assert sorted(u for _, u in links) == [
        "https://example.invalid/a/all.zip", "https://example.invalid/a/leisure_boats.zip?v=1"]
    assert sources.pick_link(links, sources.WORLDBANK_LEISURE).endswith("leisure_boats.zip?v=1")
    # None, or more than one: stops, and lists what there is.
    with pytest.raises(ValueError, match="all.zip"):
        sources.pick_link(links, (("sailing",),))
    with pytest.raises(ValueError, match="2 files"):
        sources.pick_link(links, (("ship",),))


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

    # 0.005 degree counts over 50.5-50 N, 1 W-0: a lane along 50.25 N,
    # three squares wide (narrower ones are taken for speckles and
    # dropped by the median filter), and a lone speckle.
    arr = np.zeros((100, 200), "f4")
    arr[49:52, :] = 10000.0
    arr[80, 100] = 5e6
    arr[0, 0] = -1  # nodata
    z = _zip_tif(tmp_path, "shipdensity_global.tif", arr, "EPSG:4326",
                 from_origin(-1, 50.5, 0.005, 0.005), nodata=-1)
    src = sources.open_worldbank(tmp_path, z)
    out = tmp_path / "out"
    index = build.build(src, out)
    assert index["tiles"] == ["n50w005"] and index["source"] == "worldbank"
    _, levels = sfais.unpack((out / "ais/tiles/n50w005.sfais.gz").read_bytes())
    # Kept on the World Bank's own 0.005 degree grid: 1000 x 1000 a tile,
    # and the 50.245-50.25 N row (and those either side) hold the whole
    # 10000 counts.
    h, _ = sfais.unpack((out / "ais/tiles/n50w005.sfais.gz").read_bytes())
    assert h["step"] == 0.005 and levels.shape == (1000, 1000)
    assert index["step"] == 0.005
    expected = 10000 / ((0.005 * 111.32) ** 2 * np.cos(np.radians(50.2475)) * 74)
    assert index["hoursAtIndex"]["99"] == pytest.approx(expected, rel=0.03)
    assert levels[950].max() == 100 and (levels[949:952, 803:998] > 0).all()
    assert levels[:949].max() == 0 and levels[952:].max() == 0  # the lane only
    assert levels[980, 900] == 0  # the speckle is gone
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


def test_median_filter_drops_lone_squares_and_keeps_lanes():
    levels = np.zeros((20, 40), "u2")
    levels[5, 7] = 9000  # a lone square
    levels[12:14, 30:32] = 8000  # a 2 x 2 group (one source square)
    levels[2:5, :] = 5000  # a lane three squares wide, round the world
    out = grid.median_filter(levels, chunk=16)
    assert out[5, 7] == 0 and (out[12:14, 30:32] == 0).all()
    # The lane stays, including where it wraps round from east to west.
    assert (out[2:5, :] == 5000).all()
    # The band to the north is used for the rows at the top.
    above = np.full((20, 40), 7000, "u2")
    top = grid.median_filter(levels, above=above, chunk=16)
    assert top[0, 0] == 5000 and out[0, 0] == 0


def test_median_cutter_ranks_the_cleaned_squares():
    band = np.zeros((grid.TILE_CELLS, grid.BAND_COLS), "f4")
    # Speckles of very high counts all over, and one quiet lane.
    rng = np.random.default_rng(1)
    rows = rng.integers(10, 490, 400)
    cols = rng.integers(10, grid.BAND_COLS - 10, 400)
    band[rows, cols] = 1e6
    band[250:253, 1000:9000] = 5.0
    plain = grid.Cutter({"source": "x"})
    plain.add_band(55, band)
    plain.finish()
    clean = grid.Cutter({"source": "x"}, median=True)
    clean.add_band(55, band)
    clean.finish()
    _, world_plain = sfais.unpack(plain.world_file())
    _, world_clean = sfais.unpack(clean.world_file())
    # Without cleaning the speckles are the busiest squares there are.
    assert world_plain.max() == 100 and (world_plain == 100).sum() >= 300
    # Cleaned, they are gone and the lane is what is left: every square
    # of it ranks the same.
    lane = world_clean[int((90 - 52.5) / 0.2)]
    assert lane.max() == 100 and (world_clean > 0).sum() == (lane > 0).sum()


def test_leisure_adds_sailing_and_pleasure_boats_of_the_same_year(tmp_path):
    from rasterio.transform import from_origin

    at = from_origin(3_490_000, 3_010_000, 1000, 1000)
    for kind, year, hours in (("sailing", 2023, 2.0), ("pleasure", 2023, 3.0)):
        _zip_tif(tmp_path, f"{kind}_{year}.tif", np.full((20, 20), hours, "f4"), "EPSG:3035",
                 at).rename(tmp_path / f"{kind}.zip")
    # Only sailing has a newer year: not used.
    newer = _zip_tif(tmp_path, "sailing_2025.tif", np.full((20, 20), 99.0, "f4"), "EPSG:3035", at)
    with zipfile.ZipFile(newer) as f, zipfile.ZipFile(tmp_path / "sailing.zip", "a") as z:
        z.writestr("folder/sailing_2025.tif", f.read("folder/sailing_2025.tif"))
    src = sources.open_leisure_emodnet(tmp_path, tmp_path)
    assert src.key == "leisure-emodnet" and src.period == "2023"
    index = build.build(src, tmp_path / "out")
    assert index["hoursAtIndex"]["50"] == pytest.approx(5.0, rel=0.05)
    assert index["credits"] == sources.CREDITS["emodnet"]
