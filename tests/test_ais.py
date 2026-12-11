"""Traffic density builder (ais_builder), with small made-up GeoTIFFs."""

import gzip
import json
import zipfile

import numpy as np
import pytest

from ais_builder import build, grid, sfais, sources


def test_encode_round_trip_within_five_percent():
    hours = np.array([0.0, 0.005, 0.01, 0.3, 2.0, 10.0, 150.0, 600.0])
    levels = sfais.encode(hours)
    assert levels[0] == 0 and levels[1] == 0 and levels[2] == 1
    back = sfais.decode(levels)
    for h, b in zip(hours[2:], back[2:]):
        assert b == pytest.approx(h, rel=0.05)


def test_encode_clips_and_ignores_missing():
    levels = sfais.encode(np.array([np.nan, -3.0, 1e9]))
    assert list(levels) == [0, 0, 255]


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
    assert list(c.tiles) == ["n50e000"]
    h, levels = sfais.unpack(c.tiles["n50e000"])
    assert (h["north"], h["west"], h["kind"]) == (55, 0, "tile")
    assert levels.shape == (500, 500) and levels.max() == sfais.encode(np.array([40.0]))[0]
    wh, world = sfais.unpack(c.world_file())
    assert world.shape == (900, 1800) and world.max() == levels.max()
    r, col = np.argwhere(world == world.max())[0]
    assert (r, col) == (int((90 - 52.5) / 0.2), int((1.235 + 180) / 0.2))
    assert c.share_at_least(10) == 1.0 and c.share_at_least(100) == 0.0
    assert c.percentile(50) == pytest.approx(40, rel=0.05)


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
    hours = sfais.decode(levels)
    # Row of 50.245-50.255 N holds half a source row of 10000 counts.
    expected = 10000 / 2 / ((0.005 * 111.32) ** 2 * np.cos(np.radians(50.25)) * 74)
    lane = hours[470:480, 400:500]  # 50.3 to 50.2 N, 1 W to 0
    assert lane.max() == pytest.approx(expected, rel=0.06)
    assert hours[:, :399].max() == 0  # west of the data (column 399 is half in)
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
    busy = np.concatenate([
        sfais.decode(lv[lv > 0])
        for lv in (sfais.unpack((out / f"ais/tiles/{t}.sfais.gz").read_bytes())[1]
                   for t in index["tiles"])
    ])
    assert np.median(busy) == pytest.approx(5.0, rel=0.05)
