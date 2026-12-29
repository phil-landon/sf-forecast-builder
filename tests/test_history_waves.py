import datetime as dt
import json
import os

import numpy as np
import pytest

from forecast_builder.sfwx import MISSING
from history_builder import era5
from history_builder import waves as w
from tests.test_history import Fake, read

QUIET = dict(log=lambda *_: None)


class Sea(Fake):
    """Waves of 1 m in 2016, 0.1 m more each year, every 9 s, from the west
    in even years and the north in odd ones. No data east of 0, nor north of
    60 until the end of January (ice)."""

    def waves(self, times, strides):
        out = []
        for s in strides:
            a = np.zeros((3, len(times), 720 // s + 1, 1440 // s + 1), "f4")
            for k, t in enumerate(times):
                a[0, k] = 1 + (t.year - 2016) / 10
                a[1, k], a[2, k] = 9, 270 if t.year % 2 == 0 else 0
                if t.month == 1 or (t.month, t.day, t.hour) == (2, 1, 0):
                    a[:, k, 600 // s + 1:] = np.nan
            a[:, :, :, 720 // s + 1:-1] = np.nan
            out.append(a)
        return out


def one(metres, period=8.0, come_from=270.0):
    return [np.full((1, 1), v) for v in (metres, period, come_from)]


def figures(*seas):
    t = w.Tally((1, 1))
    for s in seas:
        t.add(*one(*s))
    return {k: v[2][0, 0] for k, v in t.statistics().items()}


def test_statistics():
    s = figures((1, 6, 270), (2.5, 8, 280), (2.49, 10, 337), (6.2, 12, 338))
    assert s["height_mean"] == pytest.approx((1 + 2.5 + 2.49 + 6.2) / 4)
    assert s["height_p10"] == pytest.approx(1) and s["height_p50"] == pytest.approx(2.5)
    assert s["height_p90"] == pytest.approx(6.2) and s["period_mean"] == 9
    # 2.49 m is not 2.5 m or more.
    assert s["over_2_5"] == 50 and s["over_0_5"] == 100 and s["over_6"] == 25
    assert (s["share_w"], s["share_nw"], s["share_n"], s["share_e"]) == (50, 25, 25, 0)
    assert s["height_w"] == pytest.approx(1.75) and np.isnan(s["height_e"])


def test_a_place_mostly_under_ice_has_no_figures():
    nothing = (np.nan, np.nan, np.nan)
    assert np.isnan(figures((1,), nothing, nothing)["height_mean"])
    s = figures((1,), (3,), nothing)
    assert s["height_mean"] == 2 and s["over_2_5"] == 50


def test_over_names():
    assert [w.over_name(m) for m in w.OVER][:4] == ["over_0_5", "over_1", "over_1_5", "over_2"]


@pytest.mark.parametrize("month", range(1, 13))
def test_months_meet_and_leave_out_29_february(month):
    times = w.month_times(2024, month)
    assert times[0] == dt.datetime(2024, month, 1) and times[1] - times[0] == dt.timedelta(hours=6)
    assert times[-1] == w.month_times(2024 + month // 12, month % 12 + 1)[0]
    assert len(times) == len(w.month_times(2023, month))
    assert not any((t.month, t.day) == (2, 29) for t in times)


@pytest.fixture(scope="module")
def january(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("waves"))
    w.build_month(out, Sea(), 1, only_tiles=["n37w007", "n67w007"], **QUIET)
    return out


def test_map_file(january):
    head, layers = read(os.path.join(january, "map", "01.sfwx.gz"))
    assert head["years"] == list(range(2016, 2026)) and head["month"] == 1
    assert "Recorded waves" in head["notes"][0]
    r, c = 90 + 18, 180 - 40
    # 2026 is only for passages that run on past New Year.
    assert layers["height_mean"][0, r, c] == pytest.approx(1.4, abs=0.051)
    assert layers["share_w"][0, r, c] == 50 and layers["share_n"][0, r, c] == 50
    assert layers["over_1_5"][0, r, c] == 50 and layers["period_mean"][0, r, c] == 9
    assert np.isnan(layers["height_mean"][0, r, 180 + 50])


def test_a_tile_keeps_each_year_apart(january):
    head, layers = read(os.path.join(january, "waves", "01", "n37w007.sfwx.gz"))
    assert head["years"] == list(range(2016, 2027)) and head["start"] == "01-01"
    assert head["hours"][:2] == [0, 6] and head["hours"][-1] == 31 * 24
    assert layers["wave_height_2018"].shape == (31 * 4 + 1, 11, 11)
    assert layers["wave_height_2018"][0, 0, 0] == pytest.approx(1.2)
    assert layers["wave_from_2018"][0, 0, 0] == 270 and layers["wave_from_2019"][0, 0, 0] == 0
    assert layers["wave_period_2026"][0, 0, 0] == 9


def test_a_tile_under_ice_is_left_out(january):
    assert os.listdir(os.path.join(january, "waves", "01")) == ["n37w007.sfwx.gz"]


@pytest.fixture
def short_months(monkeypatch):
    """Only the start and the end of each month: the index needs no more."""
    whole = w.month_times
    monkeypatch.setattr(w, "month_times", lambda y, m: whole(y, m)[:3] + whole(y, m)[-1:])


def test_finish(tmp_path, short_months):
    for m in range(1, 13):
        w.build_month(str(tmp_path), Sea(), m, years=[2024, 2025], only_tiles=["n37w007", "n67w007"], **QUIET)
        if m == 11:
            with pytest.raises(FileNotFoundError):
                w.finish(str(tmp_path))
    index = w.finish(str(tmp_path), created="2026-12-29T00:00:00Z")
    assert index == json.load(open(tmp_path / "index.json"))
    assert index["years"] == [2024, 2025] and index["tiles"] == ["n37w007"]
    assert index["some"] == {"%02d" % m: ["n67w007"] for m in range(2, 13)}
    assert index["parts"]["02"] == {"start": "02-01", "years": [2024, 2025, 2026]}
    assert (index["waveDegrees"], index["tileDegrees"], index["everyHours"]) == (0.75, 7.5, 6)
    _, layers = read(tmp_path / "map" / "year.sfwx.gz")
    assert layers["height_p50"].shape == (12, 181, 361)


def test_finish_refuses_months_of_other_years(tmp_path, short_months):
    for m in range(1, 13):
        w.build_month(str(tmp_path), Sea(), m, years=[2025] if m == 6 else [2024], only_tiles=["n37w007"], **QUIET)
    with pytest.raises(ValueError):
        w.finish(str(tmp_path))


def test_gaps_are_allowed_in_waves_but_never_a_whole_field(monkeypatch):
    from numcodecs import Blosc
    field = np.full((721, 1440), np.nan, "<f4")
    monkeypatch.setattr(era5, "fetch", lambda path: Blosc().encode(field.tobytes()))
    source, when = era5.Era5(), [dt.datetime(2025, 1, 1)]
    with pytest.raises(ValueError):
        source.waves(when, (4,))
    field[100] = 2
    assert np.nanmax(source.waves(when, (4,))[0]) == 2
    with pytest.raises(ValueError):
        source.winds(when, (4,))


def test_missing_is_what_a_tile_with_no_sea_holds():
    seas = [np.full((3, 5, 241, 481), MISSING, "<i2")]
    assert w.wave_tile(1, (37.5, -7.5), [2025], seas) is None
