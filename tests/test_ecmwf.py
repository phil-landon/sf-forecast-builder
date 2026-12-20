import datetime as dt
import json

import numpy as np
import pytest

from forecast_builder import ecmwf, grid

RUN = dt.datetime(2026, 12, 9, 12, tzinfo=dt.timezone.utc)


def test_url():
    assert ecmwf.url(RUN, "wave", 36).endswith(
        "/20261209/12z/ifs/0p1/wave/20261209120000-36h-wave-fc-sfc.grib2")
    assert ecmwf.url(RUN, "oper", 0, "index").endswith("-0h-oper-fc-sfc.index")
    # The 0.25 degree files have no "-sfc" in their names.
    assert ecmwf.url(RUN, "oper", 6, "index", "0p25").endswith(
        "/20261209/12z/ifs/0p25/oper/20261209120000-6h-oper-fc.index")


def test_run_lengths_and_tails():
    six = RUN.replace(hour=6)
    assert ecmwf.run_hours(RUN) == 360 and ecmwf.run_hours(six) == 144
    assert ecmwf.tail_run(RUN) is None and ecmwf.tail_run(six) == RUN.replace(hour=0)
    assert ecmwf.tail_run(RUN.replace(hour=18)) == RUN


def test_read_index_keeps_single_level_fields():
    lines = [
        {"levtype": "sfc", "param": "10u", "_offset": 100, "_length": 50},
        {"levtype": "pl", "param": "u", "_offset": 0, "_length": 10},
        {"levtype": "sfc", "param": "swh", "_offset": 200, "_length": 1},
    ]
    text = "\n".join(json.dumps(x) for x in lines) + "\nnot json\n"
    assert ecmwf.read_index(text) == {"10u": (100, 149), "swh": (200, 200)}


def test_pick_tries_names_in_order():
    assert ecmwf.pick(("10fg", "10fg3"), {"10fg3": 1}) == "10fg3"
    assert ecmwf.pick(("a",), {}) is None


def test_latest_run_steps_back_to_a_complete_run():
    now = dt.datetime(2026, 12, 10, 3, 30, tzinfo=dt.timezone.utc)
    ready = {dt.datetime(2026, 12, 9, 12, tzinfo=dt.timezone.utc)}
    assert ecmwf.latest_run(168, now, lambda r, s, h: r in ready) == min(ready)


def test_latest_run_takes_the_06_and_18_runs():
    now = dt.datetime(2026, 12, 20, 18, 5, tzinfo=dt.timezone.utc)
    six, midnight = now.replace(hour=6, minute=0), now.replace(hour=0, minute=0)
    asked = []

    def has(r, s, h):
        asked.append((r.hour, h))
        # 06 UTC out to its end (144); 00 UTC out to 360; 12 UTC not yet.
        return (r == six and h <= 144) or (r == midnight and h <= 360)

    assert ecmwf.latest_run(360, now, has) == six
    assert (6, 144) in asked and (0, 360) in asked  # its own end, then its tail's
    # A 06 run that stopped at 90 hours, as ECMWF's pages say, isn't used.
    assert ecmwf.latest_run(360, now, lambda r, s, h: (r == six and h <= 90) or
                            (r == midnight and h <= 360)) == midnight
    # A short build (--hours 48) needs no tail.
    assert ecmwf.latest_run(48, now, lambda r, s, h: r == six) == six


def test_latest_run_waits_for_a_whole_run():
    # 12 UTC's first hours are out but not its last: still 06 UTC.
    now = dt.datetime(2026, 12, 20, 20, 0, tzinfo=dt.timezone.utc)
    six, twelve = now.replace(hour=6, minute=0), now.replace(hour=12, minute=0)
    assert ecmwf.latest_run(360, now, lambda r, s, h: (r == twelve and h < 360) or
                            r == six or r < six) == six


class FakeHours(ecmwf.Source):
    """wind_u = the forecast hour it was read at, + 1000 for the tail run."""

    def __init__(self, run, tail=None):
        super().__init__(run, tail=tail)
        self.grid = grid.Grid(0, 0, 1, 2, 2)

    def field(self, stream, names, hour):
        if names == ("10u",):
            return np.full((2, 2), hour + (1000 if self.run.hour % 12 == 0 else 0), np.float32)
        return None


def test_short_run_takes_later_hours_from_its_tail():
    six = RUN.replace(hour=6)
    s = FakeHours(six, tail=FakeHours(six - dt.timedelta(hours=6)))
    assert float(s.fields(144)["wind_u"][0, 0]) == 144  # its own
    # Hour 150 of the 06 run is hour 156 of the 00 run: the same moment.
    assert float(s.fields(150)["wind_u"][0, 0]) == 1156
    assert s.tail_info([0, 144, 150, 360]) == {"run": "2026-12-09T00:00:00Z", "fromHour": 150}
    assert s.tail_info([0, 48]) is None
    assert FakeHours(RUN).tail is None and FakeHours(RUN).tail_info([360]) is None


def test_short_run_makes_its_own_tail():
    s = ecmwf.Source(RUN.replace(hour=18), "0p25")
    assert s.tail.run == RUN and s.tail.resolution == "0p25"
    assert s.grid.step == 0.25 and s.last_hour == 144


def test_latest_run_gives_up_after_two_days():
    now = dt.datetime(2026, 12, 10, 3, tzinfo=dt.timezone.utc)
    with pytest.raises(RuntimeError):
        ecmwf.latest_run(168, now, lambda r, s, h: False)


class RainEcmwf(ecmwf.Source):
    """ECMWF source whose "tp" is made up: 1 mm an hour since the start,
    in metres as ECMWF gives it."""

    def __init__(self):
        super().__init__(RUN)
        self.grid = grid.Grid(0, 0, 1, 2, 2)
        self.fetched = []

    def field(self, stream, names, hour):
        if names != ("tp",):
            return None
        self.fetched.append(hour)
        return np.full((2, 2), hour / 1000.0, np.float32)


def test_rain_is_mm_an_hour_since_the_previous_time():
    s = RainEcmwf()
    assert "rain" not in s.fields(0)
    assert float(s.fields(6)["rain"][0, 0]) == pytest.approx(1.0)
    assert float(s.fields(54)["rain"][0, 0]) == pytest.approx(1.0)
    s.fields(3)
    # each total is downloaded once, though two times need it
    assert sorted(s.fetched) == [3, 6, 48, 54]
    assert ecmwf.LAYERS["rain"][2] == "mm/h"
