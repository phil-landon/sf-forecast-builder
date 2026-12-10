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
