"""The everyday weather (forecast_builder/weather.py), with made-up fields."""

import datetime as dt
import gzip
import json
import os
import tempfile
import unittest

import numpy as np

from forecast_builder import build, grid, models, sfwx, weather

RUN = dt.datetime(2026, 12, 26, 0, tzinfo=dt.timezone.utc)
G = grid.Grid.world(5)  # a tiny world


class FakeMain:
    """A main forecast where every field is the same all over."""

    grid = G

    def __init__(self, missing=()):
        self.missing = missing

    def field(self, stream, names, hour):
        name = names[0]
        if name in self.missing or (name, hour) in self.missing:
            return None
        v = {"10u": 5.0, "10v": -3.0, "2t": 273.15 + 11.0, "tcc": 0.6,
             "tp": 0.001 * hour, "sf": 0.0005 * hour}[name]  # 1 and 0.5 mm an hour
        return np.full((G.rows, G.cols), v, np.float32)


class FakeSource(weather.Source):
    """Member m has 0.3 mm of rain in the spell ending at hour 3 * (m + 1),
    so in any 3 hours exactly one member of 50 is wet, and in 24 hours 8."""

    def __init__(self, **kw):
        super().__init__(RUN, main=FakeMain(**kw))
        self.reads = []

    def read_totals(self, hour):
        self.reads.append(hour)
        out = np.zeros((50, G.rows, G.cols), np.uint16)
        for m in range(50):
            if hour >= 3 * (m + 1):
                out[m] = 3
        return out


class ChanceTest(unittest.TestCase):
    def test_share_of_members_with_enough_rain(self):
        before = np.zeros((4, 1, 1), np.uint16) + 7
        now = before + np.array([0, 1, 2, 30], np.uint16)[:, None, None]
        self.assertEqual(weather.chance(now, before).tolist(), [[50.0]])

    def test_a_day_is_counted_member_by_member(self):
        s = FakeSource()
        f = s.fields(24)
        self.assertAlmostEqual(float(f["rain_chance"][0, 0]), 2.0, places=4)
        self.assertAlmostEqual(float(f["rain_chance_day"][0, 0]), 16.0, places=4)
        self.assertAlmostEqual(float(s.fields(48)["rain_chance_day"][0, 0]), 16.0, places=4)

    def test_no_day_chance_before_a_whole_day(self):
        self.assertNotIn("rain_chance_day", FakeSource().fields(21))

    def test_a_missing_member_means_no_chance_not_a_guess(self):
        class Short(FakeSource):
            def read_totals(self, hour):
                return None

        f = Short().fields(24)
        self.assertNotIn("rain_chance", f)
        self.assertNotIn("rain_chance_day", f)
        self.assertIn("temperature", f)


class FieldsTest(unittest.TestCase):
    def test_units(self):
        f = FakeSource().fields(6)
        for layer, want in (("temperature", 11), ("cloud", 60), ("rain", 1.0),
                            ("snow", 0.5), ("wind_u", 5), ("wind_v", -3)):
            self.assertAlmostEqual(float(f[layer][3, 3]), want, places=3, msg=layer)

    def test_the_start_has_no_rain(self):
        self.assertEqual(set(FakeSource().fields(0)),
                         {"temperature", "cloud", "wind_u", "wind_v"})

    def test_rain_is_left_out_when_the_time_before_is_missing(self):
        self.assertNotIn("rain", FakeSource(missing=(("tp", 3),)).fields(6))

    def test_totals_are_read_once_and_let_go(self):
        s = FakeSource()
        hours = models.ECMWF_WEATHER.hours()
        s.prefetch(hours)
        most = 0
        for h in hours:
            s.fields(h)
            most = max(most, len(s._totals))
        self.assertEqual(sorted(s.reads), hours[1:])
        self.assertLessEqual(most, 9)
        self.assertEqual(s._totals, {})


class IndexTest(unittest.TestCase):
    def test_members_in_order_and_only_rain(self):
        def line(**kw):
            return json.dumps(dict({"type": "pf", "levtype": "sfc", "param": "tp"}, **kw))

        text = "\n".join([
            line(number="2", _offset=100, _length=10),
            line(number="1", _offset=300, _length=20),
            line(number="1", _offset=0, _length=5, param="2t"),
            "not json"])
        self.assertEqual(weather.read_members(text), [(300, 319), (100, 109)])

    def test_waits_for_the_ensemble(self):
        now = dt.datetime(2026, 12, 26, 14, tzinfo=dt.timezone.utc)
        out = {(6, "oper"), (0, "oper"), (0, "enfo")}  # 06 UTC: ensemble not out yet
        run = weather.latest_run(now=now, has=lambda r, s, h: r.day == 26 and (r.hour, s) in out)
        self.assertEqual(run, RUN)


class BuildTest(unittest.TestCase):
    def test_tiles_of_land_and_sea_with_every_layer(self):
        spec = models.ECMWF_WEATHER
        hours = spec.hours()
        self.assertEqual((hours[0], hours[17], hours[-1], len(hours)), (0, 51, 120, 41))
        with tempfile.TemporaryDirectory() as d:
            index = build.build(d, FakeSource(), RUN, hours, spec=spec, log=lambda *_: None)
            self.assertEqual(len(index["bandTiles"]), 36 * 72)  # no sea mask asked for
            self.assertEqual(index["bandVersions"], [120])
            self.assertEqual(index["hours"], hours)
            with open(os.path.join(d, "main", "band", "n50e010.h120.sfwx.gz"), "rb") as f:
                head, layers = sfwx.unpack(gzip.decompress(f.read()))
        self.assertEqual(head["provider"], "ecmwf-weather-band")
        self.assertEqual(set(layers), set(weather.LAYERS))


if __name__ == "__main__":
    unittest.main()
