"""The surge file (surge_builder/), on small made-up runs: no network."""

import datetime as dt
import gzip
import json
import struct
import unittest

import numpy as np

from surge_builder import build, noaa

RUN = dt.datetime(2026, 12, 28, 0, tzinfo=dt.timezone.utc)


def netcdf(points, rows, first_hour=-5, step=3600.0):
    """A classic netCDF file as NOAA writes them: node places, then an hour's
    time and heights after another."""
    num = lambda n: struct.pack(">I", n)
    text = lambda s: num(len(s)) + s.encode() + b"\0" * (-len(s) % 4)
    lats, lons = points
    n = len(lats)
    base = RUN + dt.timedelta(hours=first_hour)
    units = "seconds since %s        ! NCDASE - BASE_DAT" % (base - dt.timedelta(days=9)).strftime("%Y-%m-%d %H:%M:%S")
    none = num(0) + num(0)

    def header(at):
        var = lambda name, dims, attrs, size, begin: (
            text(name) + num(len(dims)) + b"".join(map(num, dims)) + attrs + num(6) + num(size) + num(begin))
        return (b"CDF\x01" + num(len(rows)) + num(10) + num(2) + text("time") + num(0) + text("node") + num(n)
                + none + num(11) + num(4)
                + var("time", [0], num(12) + num(1) + text("units") + num(2) + text(units), 8, at + 16 * n)
                + var("x", [1], none, 8 * n, at) + var("y", [1], none, 8 * n, at + 8 * n)
                + var("zeta", [0, 1], none, 8 * n, at + 16 * n + 8))

    data = header(len(header(0))) + np.array(lons, ">f8").tobytes() + np.array(lats, ">f8").tobytes()
    for i, row in enumerate(rows):
        data += struct.pack(">d", 9 * 86400 + i * step) + np.array(row, ">f8").tobytes()
    return data


def reader(files):
    def get(url, first=None, size=0):
        data = next(d for name, d in files.items() if name in url)
        return data if first is None else data[first:first + size]
    return get


def read(raw):
    d = gzip.decompress(raw)
    assert d[:8] == build.MAGIC
    n = struct.unpack("<I", d[8:12])[0]
    head = json.loads(d[12:12 + n])
    k, t = head["squares"], len(head["hours"])
    at = 12 + n
    return (head, np.frombuffer(d, "<u4", k, at).tolist(),
            np.frombuffer(d, "i1", k * t, at + 4 * k).reshape(k, t))


class FileTest(unittest.TestCase):
    def test_an_hour_is_found_and_dry_ground_is_no_figure(self):
        f = noaa.Field(RUN, noaa.TIDE, reader(
            {"htp": netcdf(([50.1, 50.2], [-1.3, -1.2]), [[i, -99999.0] for i in range(9)])}))
        self.assertEqual(f.last_hour(), 3)
        np.testing.assert_array_equal(f.at(0), [5, np.nan])
        np.testing.assert_array_equal(f.at(3), [8, np.nan])
        np.testing.assert_allclose(f.places()[0], [50.1, 50.2])
        with self.assertRaises(ValueError):
            f.at(4)

    def test_a_changed_layout_stops_the_build(self):
        with self.assertRaises(RuntimeError):
            noaa.Field(RUN, noaa.TIDE, reader({"htp": b"\x89HDF\r\n\x1a\n" + b"\0" * 99}))
        with self.assertRaises(RuntimeError):
            noaa.Field(RUN, noaa.TIDE, reader({"htp": netcdf(([1], [1]), [[0]] * 5, step=360.0)}))

    def test_newest_run_needs_both_files(self):
        def listing(run):
            names = {dt.datetime(2026, 12, 28, 12): [noaa.TIDE],
                     dt.datetime(2026, 12, 28, 6): [noaa.TIDE, noaa.WITH_WEATHER]}.get(run.replace(tzinfo=None), [])
            return "".join("<Key>%s</Key>" % noaa._name(run, n) for n in names)
        now = dt.datetime(2026, 12, 29, 2, 40, tzinfo=dt.timezone.utc)
        self.assertEqual(noaa.newest_run(now, listing), RUN.replace(hour=6))
        with self.assertRaises(RuntimeError):
            noaa.newest_run(now, lambda run: "")


class Made:
    """A run with a point in every coast square's middle but [without]."""

    run = RUN

    def __init__(self, metres, without=()):
        self.metres = metres
        sq = np.flatnonzero(build.coast_mask())
        self.squares = sq[~np.isin(sq, list(without))]

    def places(self):
        return (self.squares // build.COLS + 0.5) / 4 - 90, (self.squares % build.COLS + 0.5) / 4 - 180

    def last_hour(self):
        return 6

    def surge(self, hour):
        return np.array([self.metres(int(s), hour) for s in self.squares], "f4")


class BuildTest(unittest.TestCase):
    cowes = int(build.square_of(np.array([50.76]), np.array([-1.3]))[0])

    def test_only_squares_where_it_matters(self):
        raw = build.build(Made(lambda s, h: -0.1 * h if s == self.cowes else 0.4))
        head, squares, v = read(raw)
        self.assertEqual(squares, [self.cowes])
        self.assertEqual(head["hours"], [0, 2, 4, 6])
        self.assertEqual(head["run"], "2026-12-28T00:00:00Z")
        np.testing.assert_allclose(v[0] * head["unit"], [0, -0.2, -0.4, -0.6], atol=0.001)

    def test_a_harbour_inland_of_the_model_takes_its_neighbours(self):
        raw = build.build(Made(lambda s, h: -0.5, without=[self.cowes]))
        _, squares, v = read(raw)
        self.assertEqual(v[squares.index(self.cowes)].tolist(), [-10] * 4)

    def test_an_empty_run_stops_the_build(self):
        with self.assertRaises(RuntimeError):
            build.build(Made(lambda s, h: float("nan")))

    def test_open_sea_is_left_out(self):
        self.assertFalse(build.coast_mask().ravel()[build.square_of(np.array([40.0]), np.array([-40.0]))[0]])

    def test_squares_wrap_at_the_date_line(self):
        self.assertEqual(build.square_of(np.array([0.0]), np.array([180.0]))[0], 360 * build.COLS)


if __name__ == "__main__":
    unittest.main()
