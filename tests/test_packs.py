"""Tests for the regional forecast packs and the 0.25 degree world tiles
(packs/). Needs numpy, scipy and eccodes."""

import datetime as dt
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "packs"))


class IconEuTest(unittest.TestCase):
    def setUp(self):
        import build_forecast_pack as bfp
        self.bfp = bfp

    def test_urls_follow_dwd_and_archive_layouts(self):
        run = dt.datetime(2026, 12, 3, 0, tzinfo=dt.timezone.utc)
        p = self.bfp.IconEu(base="https://opendata.dwd.de/weather/nwp/v1/m/icon-eu",
                            mirror="https://example.org/icon-eu/icosahedral")
        self.assertEqual(
            p.url(run, "wind_u", 6),
            "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/U_10M/r/"
            "2026-12-03T00%3A00/s/PT006H00M.grib2")
        self.assertEqual(
            p.url(run, "gust", 81, p.bases[1]),
            "https://example.org/icon-eu/icosahedral/2026-12-03T00/VMAX_10M/PT081H00M.grib2")
        self.assertTrue(p.land_url(run).endswith("/p/FR_LAND/r/2026-12-03T00%3A00/s/PT000H00M.grib2"))

    def test_hours_hourly_then_three_hourly(self):
        h = self.bfp.IconEu().hours(120)
        self.assertEqual(h[:3], [0, 1, 2])
        self.assertIn(72, h)
        self.assertNotIn(73, h)
        self.assertEqual(h[-1], 120)

    def test_files_are_cached(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "a.grib2")
            with open(src, "wb") as f:
                f.write(b"GRIB data")
            cache = os.path.join(d, "cache")
            url = "file://" + src
            self.assertEqual(self.bfp.fetch_cached(url, cache), b"GRIB data")
            os.remove(src)  # a second read must come from the cache
            self.assertEqual(self.bfp.fetch_cached(url, cache), b"GRIB data")

    def test_regridder_moves_cells_onto_a_regular_grid(self):
        # Fake "triangle" cells: a scattered cloud over a small box, with a
        # value that rises smoothly to the east. The regular grid must
        # follow it, and points outside the cells get no value.
        rng = np.random.default_rng(1)
        clat = rng.uniform(49.0, 52.0, 4000)
        clon = rng.uniform(-3.0, 1.0, 4000)
        vals = clon * 2.0 + 10.0
        vals[0] = np.nan  # a missing cell is skipped, not spread
        rg = self.bfp.Regridder(clat, clon, (49.5, 53.5, -2.5, 0.5), 0.25)
        out = rg.apply(vals)
        self.assertEqual(out.shape, (17, 13))
        r, c = 4, 6  # 50.5N, 1.0W
        self.assertAlmostEqual(out[r, c], 8.0, delta=0.1)
        self.assertTrue(np.isnan(out[-1, 0]))  # 53.5N: no cells there
        cut, grid = rg.cut(out, (50.0, 51.0, -1.5, -0.5))
        self.assertEqual((grid["rows"], grid["cols"]), (5, 5))
        self.assertEqual((grid["lat0"], grid["lon0"]), (50.0, -1.5))
        self.assertAlmostEqual(cut[2, 2], 8.0, delta=0.1)

    def test_provider_is_registered(self):
        self.assertIn("icon-eu", self.bfp.PROVIDERS)


class IconTilesTest(unittest.TestCase):
    def test_tiles_lie_inside_the_grid_and_line_up(self):
        import build_world_tiles as bwt
        s0, n0, w0, e0 = bwt.IconEu.domain
        rows = int(round((n0 - s0) / bwt.ICON_STEP)) + 1
        cols = int(round((e0 - w0) / bwt.ICON_STEP)) + 1
        sea = np.ones((rows, cols), bool)
        tiles = list(bwt.icon_tiles(sea))
        names = {t[0] for t in tiles}
        self.assertIn("n50w005", names)       # the Channel
        self.assertNotIn("n25w005", names)    # south of the grid
        self.assertNotIn("n70w005", names)    # north of 70.5 N
        self.assertNotIn("n50w025", names)    # west of 23.5 W
        n = int(round(bwt.TILE_DEG / bwt.ICON_STEP)) + 1
        for name, south, west, r0, c0 in tiles:
            self.assertAlmostEqual(s0 + r0 * bwt.ICON_STEP, south)
            self.assertAlmostEqual(w0 + c0 * bwt.ICON_STEP, west)
            self.assertLessEqual(r0 + n, rows)
            self.assertLessEqual(c0 + n, cols)
        # An all-land tile is left out.
        land = sea.copy()
        _, _, _, r0, c0 = next(t for t in tiles if t[0] == "n50w005")
        land[r0:r0 + n, c0:c0 + n] = False
        self.assertNotIn("n50w005", {t[0] for t in bwt.icon_tiles(land)})


class PackHelpersTest(unittest.TestCase):
    def setUp(self):
        import build_forecast_pack as bfp
        self.bfp = bfp

    def test_trimmed_indices(self):
        hours = [0, 1, 2, 3, 6, 9, 12, 48, 51]
        self.assertEqual(self.bfp.trimmed_indices(hours, 12, 3), [0, 3, 4, 5, 6])
        self.assertEqual(self.bfp.trimmed_indices(hours, 48, 6), [0, 4, 6, 7])

    def test_delta_rows_skip_missing_squares(self):
        m = self.bfp.MISSING
        a = np.array([[[5, m, 7, 4]]], dtype="<i2")
        self.assertEqual(self.bfp.delta_rows(a).tolist(), [[[5, m, 2, -3]]])

    def test_ecmwf_gust_name_changes_after_90_hours(self):
        self.assertEqual(self.bfp.ecmwf_param("10fg", {"10fg3": 1}), "10fg3")
        self.assertIsNone(self.bfp.ecmwf_param("10fg", {}))
