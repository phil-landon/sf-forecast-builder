"""Reads NOAA's STOFS-2D-Global forecast: how high the sea will stand all over
the world for the next 180 hours, on about 13 million points that crowd
together at the coasts.

Each run (00, 06, 12 and 18 UTC) has files of 10 to 20 GB, so they are never
downloaded whole: the figures lie uncompressed in the file, so the hours wanted
are asked for by where they are in it. Two files are read,

    fields.cwl.noanomaly   tide and weather together
    fields.htp             the tide alone

and the weather's part is the first less the second. NOAA has that ready made
(fields.swl), but with a correction from tide gauges in it, mostly in the US,
that also moves the average level: that isn't weather, so it is left out.
"""

from __future__ import annotations

import datetime as dt
import re
import time
import urllib.error
import urllib.request

import numpy as np

BUCKET = "https://noaa-gestofs-pds.s3.amazonaws.com/"
WITH_WEATHER, TIDE = "fields.cwl.noanomaly", "fields.htp"
CREDIT = "NOAA STOFS-2D-Global"
AGENT = {"User-Agent": "forecast-builder/0.1"}

# Dry ground is -99999 in the file, and no surge is anywhere near this high.
SANE_METRES = 15.0


def _get(url: str, first: int | None = None, size: int = 0) -> bytes:
    """A file, or [size] bytes of it from [first]; tried four times."""
    headers = dict(AGENT)
    if first is not None:
        headers["Range"] = "bytes=%d-%d" % (first, first + size - 1)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as r:
                data = r.read()
            if first is not None and len(data) != size:
                raise OSError("got %d bytes of %d" % (len(data), size))
            return data
        except (OSError, urllib.error.URLError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError


def _name(run: dt.datetime, what: str) -> str:
    return run.strftime("stofs_2d_glo.%Y%m%d/stofs_2d_glo.t%Hz.") + what + ".nc"


def newest_run(now: dt.datetime, listing=None) -> dt.datetime:
    """The newest run with both files there, looking two days back."""
    listing = listing or list_run
    for back in range(3):
        day = (now - dt.timedelta(days=back)).replace(minute=0, second=0, microsecond=0)
        for hour in (18, 12, 6, 0):
            run = day.replace(hour=hour)
            names = set(re.findall(r"<Key>(.*?)</Key>", listing(run)))
            if {_name(run, WITH_WEATHER), _name(run, TIDE)} <= names:
                return run
    raise RuntimeError("no complete run in the last three days")


def list_run(run: dt.datetime) -> str:
    return _get(BUCKET + "?list-type=2&prefix=" + _name(run, "fields.")[:-3]).decode()


class _Header:
    """The header of a classic netCDF file (the "CDF" 1 and 2 layouts): what
    is in it and where. Read by hand as the libraries want the whole file."""

    def __init__(self, data: bytes):
        if data[:4] not in (b"CDF\x01", b"CDF\x02"):
            raise RuntimeError("the file's layout has changed")
        self._d, self._at, wide = data, 4, data[3] == 2
        self.records = self._int()
        dims = [(self._text(), self._int()) for _ in range(self._count())]
        self._attributes()
        self.vars = {}
        for _ in range(self._count()):
            name = self._text()
            shape = [dims[self._int()][1] for _ in range(self._int())]
            attrs = self._attributes()
            kind, size = self._int(), self._int()
            begin = self._int() << 32 | self._int() if wide else self._int()
            self.vars[name] = {"shape": shape, "attrs": attrs, "kind": kind, "size": size, "begin": begin}
        # Each hour's figures for the variables that change with time (their
        # first length is 0 here) follow one another, an hour at a time.
        self.record_size = sum(v["size"] for v in self.vars.values() if v["shape"][:1] == [0])

    def _int(self) -> int:
        self._at += 4
        return int.from_bytes(self._d[self._at - 4:self._at], "big")

    def _bytes(self, n: int) -> bytes:
        self._at += (n + 3) // 4 * 4
        if self._at > len(self._d):
            raise RuntimeError("the file's header is longer than expected")
        return self._d[self._at - (n + 3) // 4 * 4:][:n]

    def _text(self) -> str:
        return self._bytes(self._int()).decode("latin-1")

    def _count(self) -> int:
        self._int()  # what kind of list it is
        return self._int()

    def _attributes(self) -> dict:
        found = {}
        for _ in range(self._count()):
            name, kind, n = self._text(), self._int(), self._int()
            raw = self._bytes(n * {1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8}[kind])
            if kind == 2:
                found[name] = raw.decode("latin-1")
        return found


_DOUBLE = 6


class Field:
    """One file, of which only the hours asked for are fetched."""

    def __init__(self, run: dt.datetime, what: str, get=_get):
        self.url, self._get = BUCKET + _name(run, what), get
        self._head = h = _Header(get(self.url, 0, 65536))
        z, t = h.vars["zeta"], h.vars["time"]
        if z["kind"] != _DOUBLE or t["kind"] != _DOUBLE or z["shape"][0] != 0 or t["shape"] != [0]:
            raise RuntimeError("%s: the file's layout has changed" % what)
        self.points = z["shape"][1]
        base = t["attrs"]["units"].split("since")[1].split("!")[0].strip()
        base = dt.datetime.strptime(base, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)

        def seconds(row: int) -> float:
            return float(np.frombuffer(get(self.url, t["begin"] + row * h.record_size, 8), ">f8")[0])

        first, second, last = seconds(0), seconds(1), seconds(h.records - 1)
        if second - first != 3600 or last - first != 3600 * (h.records - 1):
            raise RuntimeError("%s: not one time an hour" % what)
        self._first = round((base + dt.timedelta(seconds=first) - run).total_seconds() / 3600)

    def places(self) -> tuple[np.ndarray, np.ndarray]:
        def read(name):
            v = self._head.vars[name]
            return np.frombuffer(self._get(self.url, v["begin"], self.points * 8), ">f8").astype("f8")
        return read("y"), read("x")

    def last_hour(self) -> int:
        return self._first + self._head.records - 1

    def at(self, hour: int) -> np.ndarray:
        """Every point's height [hour] hours after the run; NaN where dry."""
        row = hour - self._first
        if not 0 <= row < self._head.records:
            raise ValueError("hour %d is not in the file" % hour)
        start = self._head.vars["zeta"]["begin"] + row * self._head.record_size
        out = np.frombuffer(self._get(self.url, start, self.points * 8), ">f8").astype("f4")
        out[~(np.abs(out) < SANE_METRES)] = np.nan
        return out


class Stofs:
    """A whole run."""

    def __init__(self, run: dt.datetime):
        self.run = run
        self._all, self._tide = Field(run, WITH_WEATHER), Field(run, TIDE)

    def places(self):
        return self._all.places()

    def last_hour(self) -> int:
        return min(self._all.last_hour(), self._tide.last_hour())

    def surge(self, hour: int) -> np.ndarray:
        """What the weather does to the sea at every point, in metres."""
        return self._all.at(hour) - self._tide.at(hour)
