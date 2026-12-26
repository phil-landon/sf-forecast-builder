"""The everyday weather, for people rather than sails: temperature, cloud,
rain, snow and the chance of rain, on land as well as at sea.

From ECMWF's free 0.25 degree files. Temperature, cloud, rain, snow and
wind come from the main forecast ("oper"). The chance of rain comes from
the ensemble ("enfo"), the same forecast run 50 times from slightly
different starts: the chance is the share of the 50 that are wet. The
members' running totals are compared with each other's earlier totals, so
"wet in these 3 hours" and "wet at some time in these 24 hours" are both
counted member by member (the 24 hour chance can't be worked out from the
3 hour ones).

Every 3 hours to 5 days, which leaves 3 whole days after today however
old the run is. Every run reaches that far, so there is no tail.
"""

import json
import threading

import numpy as np

from . import ecmwf, grid

RESOLUTION = "0p25"
MAX_HOURS = 120
STEP_HOURS = 3
DAY_HOURS = 24
MEMBERS = 50
# A 3 hour or 24 hour spell counts as wet from this much rain. Less is a
# trace that wouldn't wet the ground, and models drizzle too readily.
WET_MM = 0.2
# Totals are kept in tenths of a millimetre, rounded, to save memory: 50
# members of 9 forecast times are held at once (about 1 GB).
TOTAL_STEP_MM = 0.1
MOST = 65000  # 6.5 m of rain: leaves room to add WET_MM in 16 bits

# Layer -> (units, scale)
LAYERS = {
    "temperature": ("degC", 0.5),  # 2 m above the ground, at that moment
    "cloud": ("%", 5.0),  # share of the sky covered, at that moment
    "rain": ("mm/h", 0.1),  # all precipitation, average since the time before
    "snow": ("mm/h", 0.1),  # the part of "rain" that falls as snow, as water
    "rain_chance": ("%", 5.0),  # some rain since the time before
    "rain_chance_day": ("%", 5.0),  # some rain in the 24 hours before
    "wind_u": ("m/s", 0.5),
    "wind_v": ("m/s", 0.5),
}

CREDITS = [
    "Weather forecasts (temperature, cloud, rain, chance of rain and wind): ECMWF "
    "open data, IFS model and ensemble. Copyright European Centre for Medium-Range "
    "Weather Forecasts (ECMWF), licensed under CC BY 4.0. The chance of rain is "
    "worked out from the 50 ensemble forecasts. The data has been cut to small "
    "areas and rounded. ECMWF accepts no liability for errors or omissions in "
    "the data.",
]


def ensemble_url(run, hour, suffix="grib2"):
    d, h = run.strftime("%Y%m%d"), run.strftime("%H")
    return "%s/%s/%sz/ifs/%s/enfo/%s%s0000-%dh-enfo-ef.%s" % (
        ecmwf.BASE, d, h, RESOLUTION, d, h, hour, suffix)


def read_members(text, param="tp"):
    """[(first_byte, last_byte)] of [param] for each ensemble member, in
    member order, from an ECMWF ensemble .index file."""
    found = {}
    for line in text.strip().splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("param") != param or e.get("levtype") != "sfc" or e.get("type") != "pf":
            continue
        start = int(e["_offset"])
        found[int(e["number"])] = (start, start + int(e["_length"]) - 1)
    return [found[n] for n in sorted(found)]


def latest_run(last_hour=MAX_HOURS, now=None, has=None):
    """The newest run whose main forecast and ensemble are both out to
    [last_hour]. [has](run, stream, hour) is for tests."""
    def out(run, stream, hour):
        address = (ensemble_url(run, hour, "index") if stream == "enfo"
                   else ecmwf.url(run, stream, hour, "index", RESOLUTION))
        return ecmwf.fetch(address) is not None

    has = has or out
    return ecmwf.latest_run(
        last_hour, now=now, resolution=RESOLUTION,
        # The waves aren't used; the ensemble is.
        has=lambda run, stream, hour: has(run, "enfo" if stream == "wave" else stream, hour))


def chance(now, before):
    """Share of members, in percent, with at least WET_MM between two
    totals ([member][row][col], in TOTAL_STEP_MM)."""
    # Both whole numbers of steps, so compare as whole numbers.
    wet = int(round(WET_MM / TOTAL_STEP_MM))
    rose = now >= before + np.uint16(wet)
    return rose.mean(axis=0, dtype=np.float32) * 100.0


class Source:
    """Reads one hour's weather. [main] reads the main forecast's fields
    (an ecmwf.Source)."""

    def __init__(self, run, main=None):
        self.run = run
        self.main = main or ecmwf.Source(run, RESOLUTION)
        self.grid = self.main.grid
        self._lock = threading.Lock()
        self._hour_locks = {}
        self._totals = {}
        self._uses = {}

    def prefetch(self, hours):
        """Counts how often each hour's ensemble totals are needed, so
        they can be let go after the last."""
        self._uses = {}
        for h in hours:
            for need in self._needs(h):
                self._uses[need] = self._uses.get(need, 0) + 1

    @staticmethod
    def _needs(hour):
        """The hours whose ensemble totals [hour]'s chances are made from."""
        if hour <= 0:
            return []
        out = [hour, hour - STEP_HOURS]
        if hour >= DAY_HOURS:
            out.append(hour - DAY_HOURS)
        return [h for h in out if h > 0]

    def read_totals(self, hour):
        """[member][row][col] rain since the start of the run, in
        TOTAL_STEP_MM, or None unless every member is there."""
        raw = ecmwf.fetch(ensemble_url(self.run, hour, "index"))
        parts = read_members(raw.decode()) if raw else []
        if len(parts) != MEMBERS:
            return None
        out = np.empty((MEMBERS, self.grid.rows, self.grid.cols), np.uint16)
        for i, part in enumerate(parts):
            data = ecmwf.fetch(ensemble_url(self.run, hour), part)
            if not data:
                return None
            mm = grid.decode_global(data, self.grid) * 1000.0
            if np.isnan(mm).any():
                return None
            out[i] = np.clip(np.round(mm / TOTAL_STEP_MM), 0, MOST)
        return out

    def totals(self, hour):
        """[read_totals], read once however many threads ask."""
        with self._lock:
            lock = self._hour_locks.setdefault(hour, threading.Lock())
        with lock:
            if hour not in self._totals:
                self._totals[hour] = self.read_totals(hour)
            return self._totals[hour]

    def _done_with(self, hour):
        with self._lock:
            for need in self._needs(hour):
                left = self._uses.get(need, 0) - 1
                self._uses[need] = left
                if left == 0:
                    self._totals.pop(need, None)

    def _chance(self, hour, spell):
        now = self.totals(hour)
        if now is None:
            return None
        if hour == spell:  # since the start of the run
            return chance(now, np.zeros((1, 1, 1), np.uint16))
        before = self.totals(hour - spell)
        return None if before is None else chance(now, before)

    def _since_before(self, name, hour):
        """Average mm an hour of a running total since the time before."""
        if hour <= 0:
            return None
        now = self.main.field("oper", (name,), hour)
        if now is None:
            return None
        if hour == STEP_HOURS:
            before = np.zeros_like(now)
        else:
            before = self.main.field("oper", (name,), hour - STEP_HOURS)
            if before is None:
                return None
        return ecmwf.rain_.rain_rate(now * 1000.0, before * 1000.0, STEP_HOURS)

    def fields(self, hour):
        """{layer: float32 array on self.grid} for one forecast hour."""
        def main(name):
            return self.main.field("oper", (name,), hour)

        out = {"wind_u": main("10u"), "wind_v": main("10v")}
        kelvin, cover = main("2t"), main("tcc")
        out["temperature"] = None if kelvin is None else kelvin - 273.15
        out["cloud"] = None if cover is None else np.clip(cover, 0, 1) * 100.0
        out["rain"] = self._since_before("tp", hour)
        out["snow"] = self._since_before("sf", hour)
        if hour > 0:
            out["rain_chance"] = self._chance(hour, STEP_HOURS)
        if hour >= DAY_HOURS:
            out["rain_chance_day"] = self._chance(hour, DAY_HOURS)
        self._done_with(hour)
        return {k: v for k, v in out.items() if v is not None}
