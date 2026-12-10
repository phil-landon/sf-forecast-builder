import datetime as dt
import json

import pytest

from forecast_builder import ecmwf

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
