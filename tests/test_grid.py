import numpy as np
import pytest

from forecast_builder import grid


def blank(value=0.0):
    return np.full((grid.ROWS, grid.COLS), value, dtype=np.float32)


def test_to_standard_flips_rolls_and_repeats_first_column():
    # ECMWF order: north first, columns from 180 E (= 180 W)
    raw = np.zeros((grid.ROWS, grid.COLS - 1), dtype=np.float32)
    raw[0, :] = 1  # 90 N row
    raw[:, 1] = 2  # 179.9 W... column after 180
    out = grid.to_standard(raw, 90.0, 180.0)
    assert out.shape == (grid.ROWS, grid.COLS)
    assert (out[-1, 2:] == 1).all()  # north is now the last row
    assert (out[:-1, 1] == 2).all()
    np.testing.assert_array_equal(out[:, 0], out[:, -1])


def test_to_standard_from_greenwich_start():
    raw = np.zeros((grid.ROWS, grid.COLS - 1), dtype=np.float32)
    raw[:, 0] = 5  # 0 degrees when the file starts at 0
    out = grid.to_standard(raw, 90.0, 0.0)
    assert (out[:, 1800] == 5).all()  # column 1800 is 0 degrees


def test_fill_from_neighbours_only_one_square_out():
    v = np.full((5, 5), np.nan, dtype=np.float32)
    v[2, 2] = 2.0
    out = grid.fill_from_neighbours(v, 1)
    assert out[1, 1] == 2.0 and out[3, 2] == 2.0
    assert np.isnan(out[0, 0])


def test_coarse_keeps_a_constant_field_and_grid_size():
    c = grid.coarse(blank(7.0), 1)
    assert c.shape == (181, 361)
    assert np.allclose(c, 7.0)
    assert grid.coarse(blank(1.0), 2).shape == (91, 181)


def test_coarse_ignores_missing_squares():
    v = blank(4.0)
    v[900:960, :] = np.nan
    c = grid.coarse(v, 1)
    assert np.allclose(c[~np.isnan(c)], 4.0)
    assert np.isnan(c[93, 10])  # wholly inside the gap (3 N)


def test_coarse_directions_average_across_north():
    v = blank(350.0)
    v[:, ::2] = 10.0
    c = grid.coarse(v, 1, direction=True)
    d = np.minimum(c, 360 - c)
    assert np.nanmax(d) < 1.0  # about 0, not 180


def test_coarse_wraps_at_the_date_line():
    v = blank(0.0)
    v[:, :3] = 10.0  # just east of 180 W
    v[:, -3:] = 10.0  # just west of 180 E (last column repeats the first)
    c = grid.coarse(v, 1)
    assert c[90, 0] == pytest.approx(c[90, -1])
    assert c[90, 0] > 0


def test_quantise():
    q = grid.quantise(np.array([1.04, np.nan, -2.0, 1e9]), 0.1)
    assert q.tolist() == [10, -32768, -20, 32767]


def test_square_names():
    assert grid.square_name(50, -5) == "n50w005"
    assert grid.square_name(-35, 170) == "s35e170"


def test_band_tiles_and_coast_squares():
    sea = np.zeros((grid.ROWS, grid.COLS), bool)
    # a sea from 40 to 45 N, 10 W to 0 with an island at 42-43 N, 5-4 W
    r0, r1 = (40 + 90) * 10, (45 + 90) * 10
    c0, c1 = (-10 + 180) * 10, 180 * 10
    sea[r0:r1, c0:c1] = True
    sea[(42 + 90) * 10:(43 + 90) * 10, (-5 + 180) * 10:(-4 + 180) * 10] = False
    tiles = {t[0] for t in grid.band_tiles(sea)}
    assert "n40w010" in tiles and "n40w005" in tiles
    assert "n00e000" not in tiles
    squares = {t[0] for t in grid.coast_squares(sea)}
    assert "n42w005" not in squares  # all land
    assert "n42w006" in squares and "n41w005" in squares  # next to the island
    assert "n40w010" in squares  # edge of the sea, land beside it
    assert "n42w008" not in squares  # open sea, no land within a square


def test_cut_includes_both_edges():
    cube = np.arange(grid.ROWS * grid.COLS, dtype=np.int32).reshape(1, grid.ROWS, grid.COLS)
    c = grid.cut(cube, 50, -5, 5, 5)
    assert c.shape == (1, 11, 11)
    assert c[0, 0, 0] == cube[0, 1400, 1750]
    assert c[0, -1, -1] == cube[0, 1450, 1800]
    assert grid.cut(cube, 175 - 90, 179, 1).shape == (1, 11, 11)
