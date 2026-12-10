"""Meteo-France AROME at 0.025 degrees (about 2.5 km): 10 m wind and gusts.

AROME covers 37.5 to 55.4 N and 12 W to 16 E (France, the Channel, the
south of England, Biscay, the western Mediterranean and Corsica). It runs
every 3 hours and reaches about 2 days (up to 51 hours); the 00, 06, 12
and 18 UTC runs are used. It is free under the French Licence Ouverte 2.0
and read from Meteo-France's open data on files.data.gouv.fr.

The files have no index, so each GRIB message's first bytes are read to
see what it holds and where the next one starts (HTTP range requests);
only the wind and gust messages are downloaded. Files come either one per
forecast hour (..._SP1__06H__<run>.grib2) or one per group of hours
(..._SP1__00H06H__<run>.grib2); whichever exists is used.
"""

import datetime as dt
import os
import struct
import threading

import numpy as np

from . import grid
from .ecmwf import fetch

BASE = os.environ.get("AROME_URL", "https://files.data.gouv.fr/meteofrance-pnt/pnt")
# The same files straight from the storage behind files.data.gouv.fr.
MIRROR = os.environ.get("AROME_MIRROR_URL", "https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net/pnt")
RESOLUTION = os.environ.get("AROME_RESOLUTION", "0025")
PACKAGE = "SP1"
RUN_EVERY_HOURS = 6
# Groups of hours in the grouped files.
GROUPS = [(0, 6), (7, 12), (13, 18), (19, 24), (25, 30), (31, 36), (37, 42), (43, 48), (49, 51)]

# Wanted messages: name -> (discipline, category, number, surface, level).
# WMO codes: 2/2 and 2/3 are the east and north wind, 2/23 and 2/24 the
# east and north gust, 2/22 the gust speed; surface 103 = metres above
# ground.
WANTED = {
    "wind_u": (0, 2, 2, 103, 10.0),
    "wind_v": (0, 2, 3, 103, 10.0),
    "gust_u": (0, 2, 23, 103, 10.0),
    "gust_v": (0, 2, 24, 103, 10.0),
    "gust": (0, 2, 22, 103, 10.0),
}


def _stamp(run):
    return run.strftime("%Y-%m-%dT%H:00:00Z")


def hour_url(run, hour, res=RESOLUTION, package=PACKAGE, base=None):
    r = _stamp(run)
    return "%s/%s/arome/%s/%s/arome__%s__%s__%02dH__%s.grib2" % (
        base or BASE, r, res, package, res, package, hour, r)


def group_url(run, first, last, res=RESOLUTION, package=PACKAGE, base=None):
    r = _stamp(run)
    return "%s/%s/arome/%s/%s/arome__%s__%s__%02dH%02dH__%s.grib2" % (
        base or BASE, r, res, package, res, package, first, last, r)


def group_of(hour):
    return next((g for g in GROUPS if g[0] <= hour <= g[1]), None)


def product(head, discipline):
    """(discipline, category, number, surface, level) from a message's
    product definition section (templates 4.0 and 4.8 share these bytes)."""
    category, number = head[9], head[10]
    surface, scale = head[22], struct.unpack(">b", head[23:24])[0]
    value = struct.unpack(">I", head[24:28])[0] / 10.0 ** scale
    return discipline, category, number, surface, round(value, 3)


def messages(address, read=fetch):
    """[(product, first_byte, last_byte)] for every message in a GRIB2 file
    with no index, reading only each message's first bytes; None if the
    file isn't there."""
    out, offset = [], 0
    while True:
        head = read(address, (offset, offset + 2047))
        if head is None and offset == 0:
            return None
        if not head or len(head) < 16 or head[:4] != b"GRIB":
            break
        discipline = head[6]
        total = struct.unpack(">Q", head[8:16])[0]
        pos, prod = 16, None
        while prod is None and pos < total:
            if pos + 28 > len(head):  # need more of the message's start
                more = read(address, (offset + len(head), offset + pos + 2047))
                if not more:
                    break
                head += more
                continue
            length, number = struct.unpack(">IB", head[pos:pos + 5])
            if number == 4:
                prod = product(head[pos:pos + 28], discipline)
            elif length < 5:
                break
            pos += length
        out.append((prod, offset, offset + total - 1))
        offset += total
    return out


def decode(raw):
    """(forecast hour, values south row first, Grid) of one message."""
    import eccodes

    gid = eccodes.codes_new_from_message(raw)
    try:
        eccodes.codes_set(gid, "missingValue", 1e20)
        ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
        vals = eccodes.codes_get_values(gid).reshape(nj, ni)
        lat1 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
        lat2 = eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees")
        lon1 = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
        step = eccodes.codes_get(gid, "jDirectionIncrementInDegrees")
        hour = int(eccodes.codes_get(gid, "endStep"))
    finally:
        eccodes.codes_release(gid)
    if lat1 > lat2:
        vals = vals[::-1]
    vals = np.where(vals > 1e19, np.nan, vals).astype(np.float32)
    lon0 = lon1 - 360 if lon1 >= 180 else lon1
    return hour, vals, grid.Grid(round(min(lat1, lat2), 6), round(lon0, 6), round(step, 6), nj, ni)


class Source:
    """Reads one hour's AROME wind and gusts; its grid comes with the data."""

    def __init__(self, run, read=fetch):
        self.run = run
        self.grid = None
        self._read = read
        self._layout = None
        self._base = BASE
        self._lock = threading.Lock()
        self._groups = {}
        self._group_locks = {g: threading.Lock() for g in GROUPS}

    def layout(self):
        """"hourly" or "grouped" (whichever this run's files are), or None."""
        with self._lock:
            if self._layout is None:
                self._layout = "none"
                for base in (BASE, MIRROR):
                    try:
                        if self._read(hour_url(self.run, 0, base=base), (0, 15)) is not None:
                            self._layout, self._base = "hourly", base
                        elif self._read(group_url(self.run, *GROUPS[0], base=base), (0, 15)) is not None:
                            self._layout, self._base = "grouped", base
                    except Exception as e:  # noqa: BLE001 (server unreachable: try the next)
                        print("  AROME: %s unreachable (%s)" % (base, e))
                    if self._layout != "none":
                        break
                    print("  AROME: no files for run %s at %s or %s" % (
                        _stamp(self.run), hour_url(self.run, 0, base=base),
                        group_url(self.run, *GROUPS[0], base=base)))
        return None if self._layout == "none" else self._layout

    def _load(self, address):
        """{hour: {layer: values}} from one file."""
        found = messages(address, self._read)
        if found and not any(prod in WANTED.values() for prod, _, _ in found):
            # Say what the file holds, so a change of codes is easy to spot.
            print("  AROME: no wind in %s; it holds %s" % (
                address.rsplit("/", 1)[-1], sorted({str(p) for p, _, _ in found})[:40]))
        per_hour = {}
        for prod, a, b in found or []:
            name = next((k for k, v in WANTED.items() if v == prod), None)
            if name is None:
                continue
            hour, vals, g = decode(self._read(address, (a, b)))
            with self._lock:
                if self.grid is None:
                    self.grid = g
                elif not self.grid.same_as(g):
                    raise RuntimeError("AROME grid changed: %r then %r" % (self.grid, g))
            per_hour.setdefault(hour, {})[name] = vals
        for fields in per_hour.values():
            # One gust speed from its two parts, if the file gives parts.
            gu, gv = fields.pop("gust_u", None), fields.pop("gust_v", None)
            if "gust" not in fields and gu is not None and gv is not None:
                fields["gust"] = np.hypot(gu, gv)
        return per_hour

    def prefetch(self, hours):
        """Read every group of hours that [hours] needs at once (grouped
        files are read message by message, so one at a time is slow)."""
        if self.layout() != "grouped":
            return
        from concurrent.futures import ThreadPoolExecutor
        groups = sorted({group_of(h) for h in hours} - {None})

        def load(g):
            with self._group_locks[g]:
                if g not in self._groups:
                    self._groups[g] = self._load(group_url(self.run, *g, base=self._base))

        with ThreadPoolExecutor(max_workers=max(1, len(groups))) as pool:
            list(pool.map(load, groups))

    def fields(self, hour):
        layout = self.layout()
        if layout == "hourly":
            return self._load(hour_url(self.run, hour, base=self._base)).get(hour, {})
        if layout == "grouped":
            g = group_of(hour)
            if g is None:
                return {}
            with self._group_locks[g]:
                if g not in self._groups:
                    self._groups[g] = self._load(group_url(self.run, *g, base=self._base))
                return self._groups[g].pop(hour, {})
        return {}


def latest_run(last_hour, now=None, read=fetch, every=3, before=None):
    """The newest run with hour min([last_hour], 36) out (some runs stop
    sooner than others; later hours are used when there), at or before
    [before] if given, looking at runs [every] hours apart."""
    need = min(last_hour, 36)
    now = before or now or dt.datetime.now(dt.timezone.utc)
    run = now.replace(minute=0, second=0, microsecond=0, hour=now.hour // every * every)
    g = group_of(need)
    for _ in range(48 // every):
        for base in (BASE, MIRROR):
            try:
                if read(hour_url(run, need, base=base), (0, 15)) is not None or \
                        (g and read(group_url(run, *g, base=base), (0, 15)) is not None):
                    return run
            except Exception:  # noqa: BLE001 (server unreachable: try the next)
                pass
        run -= dt.timedelta(hours=every)
    raise RuntimeError("No complete AROME run in the last two days")
