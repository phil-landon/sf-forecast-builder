import datetime as dt
import gzip
import json
import os

import numpy as np
import pytest

from forecast_builder import grid
from forecast_builder.sfwx import unpack
from history_builder import build as b
from history_builder import era5


class Fake:
    """Steady winds: from the west in even years, from the north in odd
    ones, 1 m/s stronger each year. Land everywhere east of 0."""

    def __init__(self, last=dt.datetime(2026, 9, 30, 23)):
        self.last = last

    def last_time(self):
        return self.last

    def land(self, stride):
        land = np.zeros((720 // stride + 1, 1440 // stride + 1))
        land[:, 720 // stride + 2:-1] = 1
        return land

    def winds(self, times, strides):
        out = []
        for s in strides:
            w = np.zeros((2, len(times), 720 // s + 1, 1440 // s + 1), "f4")
            for k, t in enumerate(times):
                strength = 5 + t.year - 2016
                w[0 if t.year % 2 == 0 else 1, k] = strength if t.year % 2 == 0 else -strength
            out.append(w)
        return out


def read(path):
    with open(path, "rb") as f:
        return unpack(gzip.decompress(f.read()))


def test_whole_years_end_with_the_last_finished_one():
    assert b.whole_years(dt.datetime(2026, 9, 30, 23)) == list(range(2016, 2026))
    assert b.whole_years(dt.datetime(2026, 12, 31, 23)) == list(range(2017, 2027))


def test_first_months_also_hold_the_next_year():
    years = list(range(2016, 2026))
    last = dt.datetime(2026, 9, 30, 23)
    assert b.years_for(1, years, last)[-1] == 2026
    assert b.years_for(3, years, last)[-1] == 2026
    assert b.years_for(4, years, last)[-1] == 2025
    assert b.years_for(3, years, dt.datetime(2026, 3, 31, 23))[-1] == 2025


@pytest.mark.parametrize("month", range(1, 13))
@pytest.mark.parametrize("year", [2023, 2024])
def test_parts_meet_and_have_the_same_length_every_year(month, year):
    first, second = b.half_times(year, month, 1), b.half_times(year, month, 2)
    nxt = b.half_times(year + month // 12, month % 12 + 1, 1)
    assert first[0] == dt.datetime(year, month, 1)
    assert first[-1] == second[0]
    assert second[-1] == nxt[0]
    assert len(second) == len(b.half_times(2021, month, 2))
    assert not any(t.month == 2 and t.day == 29 for t in first + second)


@pytest.mark.parametrize("from_deg,name", [
    (0, "n"), (22, "n"), (23, "ne"), (90, "e"), (180, "s"), (270, "w"), (337, "nw"), (338, "n")])
def test_direction_is_where_the_wind_comes_from(from_deg, name):
    r = np.radians(from_deg)
    k = b.direction_of(np.array(-10 * np.sin(r)), np.array(-10 * np.cos(r)))
    assert b.DIRECTIONS[int(k)] == name


def test_statistics():
    # Three times from the west at 6, 12 and 18 m/s, and one calm.
    u = np.array([6.0, 12.0, 18.0, 0.5]).reshape(4, 1, 1)
    s = {k: v[2][0, 0] for k, v in b.statistics(u, np.zeros_like(u)).items()}
    assert s["share_w"] == 75 and s["calm"] == 25 and s["share_e"] == 0
    assert s["speed_w"] == pytest.approx(12)
    assert np.isnan(s["speed_e"])
    assert s["strong"] == 50 and s["gale"] == 25
    assert s["speed_p50"] == pytest.approx(9)
    assert sum(s["share_" + d] for d in b.DIRECTIONS) + s["calm"] == 100


def test_near_sea_keeps_the_shore_only():
    land = np.ones((5, 9))
    land[2, 4] = 0
    keep = b.near_sea(land)
    assert keep[1:4, 3:6].all() and keep.sum() == 9


def test_to_standard_turns_era5_round():
    lat = np.linspace(90, -90, 721)[:, None] + np.zeros(1440)
    lon = np.zeros((721, 1)) + (np.arange(1440) * 0.25 + 180) % 360 - 180
    for stride in (4, 6):
        a, o = era5.to_standard(lat, stride), era5.to_standard(lon, stride)
        assert a.shape == (720 // stride + 1, 1440 // stride + 1)
        assert a[0, 0] == -90 and a[-1, 0] == 90
        assert o[0, 0] == -180 and o[0, 1] == -180 + stride / 4 and o[0, -1] == -180


@pytest.fixture(scope="module")
def january(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("history"))
    b.build_month(out, Fake(), 1, only_tiles=["n15w045", "s15w180"], log=lambda *_: None)
    return out


def test_map_file(january):
    head, layers = read(os.path.join(january, "map", "01.sfwx.gz"))
    assert head["years"] == list(range(2016, 2026)) and head["month"] == 1
    r, c = 90 + 18, 180 - 40
    # Half the years from the west, half from the north; 2026 isn't counted.
    assert layers["share_w"][0, r, c] == 50 and layers["share_n"][0, r, c] == 50
    assert layers["speed_mean"][0, r, c] == pytest.approx(9.5)
    assert np.isnan(layers["speed_mean"][0, r, 180 + 50])  # inland


def test_wind_tile_keeps_each_year_apart(january):
    head, layers = read(os.path.join(january, "winds", "01-1", "n15w045.sfwx.gz"))
    assert head["years"] == list(range(2016, 2027))
    assert head["start"] == "01-01" and head["hours"][-1] == 15 * 24
    assert head["area"]["north"] == 30 and head["area"]["east"] == -30
    assert (layers["wind_u_2018"] == 7).all() and (layers["wind_v_2018"] == 0).all()
    assert (layers["wind_v_2019"] == -8).all()
    second, _ = read(os.path.join(january, "winds", "01-2", "n15w045.sfwx.gz"))
    assert second["start"] == "01-16" and second["hours"][-1] == 16 * 24


def test_only_tiles_with_sea():
    keep = Fake().land(b.WIND_STRIDE) < 0.5
    names = {grid.square_name(*t) for t in b.tiles(keep)}
    assert "n15w045" in names and "n15e045" not in names


def test_finish_needs_every_month(january):
    with pytest.raises(FileNotFoundError):
        b.finish(january)


def test_finish(tmp_path):
    for m in range(1, 13):
        b.build_month(str(tmp_path), Fake(), m, years=[2024, 2025], only_tiles=["n15w045"],
                      log=lambda *_: None)
    index = b.finish(str(tmp_path), created="2026-12-25T00:00:00Z")
    assert index == json.load(open(tmp_path / "index.json"))
    assert index["years"] == [2024, 2025] and index["tiles"] == ["n15w045"]
    assert index["parts"]["02-2"] == {"start": "02-16", "years": [2024, 2025, 2026]}
    assert index["parts"]["12-1"]["years"] == [2024, 2025]
    head, layers = read(tmp_path / "map" / "year.sfwx.gz")
    assert layers["speed_p50"].shape == (12, 181, 361)
    # A part with other tiles is a broken build.
    os.rename(tmp_path / "winds" / "05-1" / "n15w045.sfwx.gz", tmp_path / "winds" / "05-1" / "n00w045.sfwx.gz")
    with pytest.raises(ValueError):
        b.finish(str(tmp_path))


def test_a_download_cut_off_part_way_is_tried_again(monkeypatch):
    import http.client

    from history_builder import era5

    class Answer:
        def __init__(self, whole):
            self.whole = whole

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            if not self.whole:
                raise http.client.IncompleteRead(b"ab", 2)
            return b"abcd"

    answers = [Answer(False), Answer(False), Answer(True)]
    monkeypatch.setattr(era5.urllib.request, "urlopen", lambda url, timeout: answers.pop(0))
    monkeypatch.setattr(era5.time, "sleep", lambda s: None)
    assert era5.fetch("x") == b"abcd"
    assert not answers
