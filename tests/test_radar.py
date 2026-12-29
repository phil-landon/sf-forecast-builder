"""The rain radar files (radar_builder), on made-up pictures.

Run from the repo root:  python -m pytest tests/test_radar.py
"""

import datetime as dt
import io
import json
import os
import tempfile
import unittest

import numpy as np

from radar_builder import __main__ as main
from radar_builder import files, move, sources

UTC = dt.timezone.utc
NOW = dt.datetime(2026, 12, 29, 12, 3, tzinfo=UTC)


def blob(rows, cols, y, x, size=12, rate=4.0):
    yy, xx = np.mgrid[0:rows, 0:cols]
    r = rate * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * size ** 2))
    return np.where(r < 0.05, 0, r).astype(np.float32)


def middle(a):
    a = np.nan_to_num(a)
    yy, xx = np.indices(a.shape)
    return (yy * a).sum() / a.sum(), (xx * a).sum() / a.sum()


class MoveTest(unittest.TestCase):
    def test_rain_goes_on_along_its_way(self):
        before, now = blob(300, 300, 100, 100), blob(300, 300, 104, 112)
        ahead = list(move.carried(now, move.motion(before, now), 4))
        y, x = middle(ahead[3])
        self.assertAlmostEqual(y, 104 + 16, delta=5)
        self.assertAlmostEqual(x, 112 + 48, delta=8)

    def test_dry_stays_dry(self):
        dry = np.zeros((200, 200), np.float32)
        for a in move.carried(dry, move.motion(dry, dry), 3):
            self.assertEqual(np.nanmax(a), 0)
            self.assertFalse(np.isnan(a).any())

    def test_what_comes_from_outside_the_radar_is_not_known(self):
        before, now = blob(300, 300, 150, 100), blob(300, 300, 150, 115)
        now[:, :20] = before[:, :20] = np.nan
        ahead = list(move.carried(now, move.motion(before, now), 4))[-1]
        self.assertTrue(np.isnan(ahead[150, 25]))
        self.assertFalse(np.isnan(ahead[150, 200]))


class FilesTest(unittest.TestCase):
    def region(self, grid, wide=5):
        return sources.Region("x", grid, wide, "http://b/", "", "", None, "Credit", "http://l")

    def test_a_byte_is_the_nearest_rate_and_no_radar_is_not_dry(self):
        got = files.coded(np.array([[0, 0.04, 0.1, 3.9, 500, np.nan]]))
        self.assertEqual([None if b == 255 else files.RATES[b] for b in got[0]],
                         [0, 0, 0.1, 4, 100, None])

    def test_tiles_lie_where_they_say(self):
        g = sources.Grid(46.0, -7.0, 300, 400, 0.02)  # 46-52 N, 7 W-1 E
        rain = np.zeros((300, 400), np.float32)
        rain[int((50.7 - 46) / 0.02), int((-1.3 + 7) / 0.02)] = 8
        tiles = {t[0]: t for t in files.cut(self.region(g), [rain])}
        self.assertEqual(sorted(tiles), ["n45e000", "n45w005", "n45w010", "n50e000", "n50w005", "n50w010"])
        _, south, west, cube = tiles["n50w005"]
        r, c = np.argwhere(cube[0] == files.RATES.index(8))[0]
        self.assertAlmostEqual(south + (r + 0.5) * 0.02, 50.7, delta=0.021)
        self.assertAlmostEqual(west + (c + 0.5) * 0.02, -1.3, delta=0.021)
        # Outside the region: not known.
        self.assertEqual(cube[0][-1, 0], files.NONE)

    def test_a_tile_no_radar_sees_is_left_out(self):
        g = sources.Grid(50.0, 0.0, 250, 500, 0.02)
        rain = np.zeros((250, 500), np.float32)
        rain[:, 250:] = np.nan
        self.assertEqual([t[0] for t in files.cut(self.region(g), [rain])], ["n50e000"])

    def test_the_overview_is_the_mean_of_what_is_known(self):
        g = sources.Grid(50.0, 0.0, 10, 10, 0.02)
        rain = np.full((10, 10), 2, np.float32)
        rain[:5, :5] = np.nan
        rain[5:, 5:8] = np.nan
        wide = files.overview(self.region(g), [rain])[0]
        two = files.RATES.index(2)
        self.assertEqual(wide.tolist(), [[files.NONE, two], [two, two]])

    def test_a_file_reads_back(self):
        g = sources.Grid(50.0, 0.0, 2, 3, 0.02)
        cube = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        head, back = files.unpack(files.pack(self.region(g), NOW, [0, 15], 50, 0, 0.02, cube))
        self.assertEqual((head["time"], head["minutes"], head["credit"]),
                         ("2026-12-29T12:03:00Z", [0, 15], "Credit"))
        self.assertTrue((back == cube).all())


class SourcesTest(unittest.TestCase):
    def test_the_list_is_read_to_its_end(self):
        region = sources.REGIONS[0]
        key = "radar/2026/12/29/%s_ODIM_ng_radar_rainrate_composite_1km_UK.h5"
        first, asked = key % "202612291130", []

        def get(url):
            asked.append(url)
            if "2026%2F12%2F28" in url or "2026%2F12%2F29" not in url:
                return b"<IsTruncated>false</IsTruncated>"
            if "start-after" not in url:
                return ("<IsTruncated>true</IsTruncated><Key>%s</Key>" % first).encode()
            return ("<IsTruncated>false</IsTruncated><Key>%s</Key><Key>%s</Key>" % (
                key % "202612291145", key % "202612290300")).encode()

        got = region.pictures(NOW, get=get)
        self.assertEqual([t.strftime("%H%M") for t in sorted(got)], ["1130", "1145"])
        self.assertEqual(got[min(got)], sources.MET_OFFICE + first)

    def test_just_after_midnight_yesterdays_are_looked_at_too(self):
        asked = []
        sources.REGIONS[1].pictures(NOW.replace(hour=0),
                                    get=lambda u: asked.append(u) or b"")
        self.assertEqual(len(asked), 2)

    def test_the_uk_picture_lies_where_it_says(self):
        import h5py
        import pyproj

        proj = "+proj=tmerc +lat_0=49 +lon_0=-2 +k=0.999601 +x_0=400000 +y_0=-100000 +ellps=airy +units=m"
        to = pyproj.Transformer.from_crs(4326, proj, always_xy=True)
        x0, y0 = -404997.0, 1549999.0
        ul = to.transform(x0, y0, direction="INVERSE")
        rain = np.zeros((2175, 1725), np.float32)
        rain[0:400] = -1  # no radar in the north
        x, y = to.transform(-1.3, 50.7)
        r, c = int((y0 - y) / 1000), int((x - x0) / 1000)
        rain[r - 2:r + 3, c - 2:c + 3] = 6
        f = io.BytesIO()
        with h5py.File(f, "w") as h:
            h["dataset1/data1/data"] = rain
            what = h.create_group("dataset1/data1/what").attrs
            what.update(gain=1.0, offset=0.0, nodata=-1.0, undetect=0.0, quantity=np.bytes_(b"RATE"))
            h.create_group("where").attrs.update(
                projdef=np.bytes_(proj.encode()), UL_lon=ul[0], UL_lat=ul[1], xscale=1000.0, yscale=1000.0)
        g = sources.REGIONS[0].grid
        got = sources.read_uk(f.getvalue(), g)
        at = lambda la, lo: got[int((la - g.south) / g.step), int((lo - g.west) / g.step)]
        self.assertAlmostEqual(at(50.7, -1.3), 6, places=3)
        self.assertEqual(at(51.5, -1.3), 0)
        self.assertTrue(np.isnan(at(60.95, -14.9)))


class FakeRegion(sources.Region):
    """Rain going east, a square a minute."""

    def __init__(self, times, bad=()):
        super().__init__("x", sources.Grid(50.0, 0.0, 250, 250, 0.02), 5, "", "", "", None, "C", "L")
        self.times, self.bad = times, bad

    def pictures(self, now, **_):
        return {t: t for t in self.times}

    def picture(self, t, **_):
        if t in self.bad:
            raise OSError("gone")
        return blob(250, 250, 120, 60 + (t - NOW).total_seconds() / 60)


def ago(*minutes):
    return [NOW - dt.timedelta(minutes=m) for m in minutes]


class BuildTest(unittest.TestCase):
    def test_an_hour_back_and_over_two_ahead(self):
        time, minutes, frames = main.frames_of(FakeRegion(ago(3, 18, 33, 48, 63)), NOW)
        self.assertEqual(time, ago(3)[0])
        self.assertEqual(minutes, list(range(-60, 136, 15)))
        self.assertEqual(len(frames), len(minutes))
        self.assertAlmostEqual(middle(frames[minutes.index(60)])[1], 57 + 60, delta=8)

    def test_pictures_a_little_early_or_late_give_the_right_speed(self):
        _, minutes, frames = main.frames_of(FakeRegion(ago(2, 13)), NOW)
        self.assertEqual(minutes[:2], [-15, 0])
        self.assertAlmostEqual(middle(frames[minutes.index(60)])[1], 58 + 60, delta=8)

    def test_an_older_picture_that_is_gone_is_only_left_out(self):
        _, minutes, _ = main.frames_of(FakeRegion(ago(3, 18, 33, 48), bad=ago(33)), NOW)
        self.assertEqual(minutes[:4], [-45, -15, 0, 15])

    def test_no_radar_rather_than_old_or_still_radar(self):
        for region in (FakeRegion([]), FakeRegion(ago(50, 65)), FakeRegion(ago(3)),
                       FakeRegion(ago(3, 18), bad=ago(18))):
            with self.assertRaises((OSError, ValueError)):
                main.frames_of(region, NOW)

    def test_one_offices_trouble_leaves_the_others(self):
        real = main.REGIONS
        now = dt.datetime.now(UTC)
        good = FakeRegion([now - dt.timedelta(minutes=m) for m in (3, 18)])
        try:
            main.REGIONS = [FakeRegion([]), good]
            with tempfile.TemporaryDirectory() as d:
                main.main([d])
                with open(os.path.join(d, "radar", "index.json")) as f:
                    index = json.load(f)
                self.assertEqual([r["tiles"] for r in index["regions"]], [["n50e000"]])
                self.assertEqual(sorted(os.listdir(os.path.join(d, "radar", "x"))),
                                 ["n50e000.sfradar.gz", "wide.sfradar.gz"])
            main.REGIONS = [FakeRegion([])]
            with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
                main.main([d])
        finally:
            main.REGIONS = real


if __name__ == "__main__":
    unittest.main()
