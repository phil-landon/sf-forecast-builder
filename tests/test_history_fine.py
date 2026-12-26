import datetime as dt
import json
import os

import numpy as np
import pytest

from history_builder import fine as f
from tests.test_history import Fake, read

QUIET = dict(log=lambda *_: None)


@pytest.mark.parametrize("south,west,name", [
    (37.5, -7.5, "n37w007"), (45, 0, "n45e000"), (-7.5, 172.5, "s07e172"), (0, -180, "n00w180")])
def test_tile_names(south, west, name):
    assert f.tile_name(south, west) == name


def test_no_two_tiles_share_a_name():
    keep = np.ones((241, 481), bool)
    corners = f.tiles(keep)
    assert len(corners) == 24 * 48 == len({f.tile_name(*c) for c in corners})


@pytest.mark.parametrize("month", range(1, 13))
@pytest.mark.parametrize("year", [2023, 2024])
def test_months_meet_and_have_the_same_length_every_year(month, year):
    times = f.month_times(year, month)
    assert times[0] == dt.datetime(year, month, 1)
    assert times[-1] == f.month_times(year + month // 12, month % 12 + 1)[0]
    assert len(times) == len(f.month_times(2021, month))
    assert not any((t.month, t.day) == (2, 29) for t in times)


def test_a_tile_keeps_each_year_apart(tmp_path):
    f.build_month(str(tmp_path), Fake(), 1, only_tiles=["n37w007"], **QUIET)
    head, layers = read(tmp_path / "winds" / "01" / "n37w007.sfwx.gz")
    assert head["years"] == list(range(2016, 2027))
    assert head["start"] == "01-01" and head["hours"][:2] == [0, 3] and head["hours"][-1] == 31 * 24
    assert head["area"]["south"] == 37.5 and head["area"]["east"] == 0
    assert layers["wind_u_2018"].shape == (31 * 8 + 1, 11, 11)
    assert (layers["wind_u_2018"] == 7).all() and (layers["wind_v_2019"] == -8).all()


class Sloping(Fake):
    """The west wind is the latitude over 10, and the south wind the
    longitude over 10, so a tile cut from the wrong place shows."""

    def winds(self, times, strides):
        out = []
        for s in strides:
            lat = np.linspace(-90, 90, 720 // s + 1)[:, None]
            lon = np.linspace(-180, 180, 1440 // s + 1)[None, :]
            one = np.stack([lat / 10 + 0 * lon, lon / 10 + 0 * lat])
            out.append(np.repeat(one[:, None], len(times), axis=1))
        return out


def test_a_tile_is_cut_from_its_own_place(tmp_path):
    f.build_month(str(tmp_path), Sloping(), 6, years=[2024, 2025], only_tiles=["n37w007"], **QUIET)
    _, layers = read(tmp_path / "winds" / "06" / "n37w007.sfwx.gz")
    u, v = layers["wind_u_2024"][0], layers["wind_v_2024"][0]
    assert u[0, 0] == pytest.approx(3.75, abs=0.26) and u[-1, 0] == pytest.approx(4.5, abs=0.26)
    assert v[0, 0] == pytest.approx(-0.75, abs=0.26) and v[0, -1] == pytest.approx(0, abs=0.26)


def test_finish(tmp_path):
    for m in range(1, 13):
        f.build_month(str(tmp_path), Fake(), m, years=[2024, 2025], only_tiles=["n15w045"], **QUIET)
        if m == 11:
            with pytest.raises(FileNotFoundError):
                f.finish(str(tmp_path))
    index = f.finish(str(tmp_path), created="2026-12-25T00:00:00Z")
    assert index == json.load(open(tmp_path / "index.json"))
    assert index["years"] == [2024, 2025] and index["tiles"] == ["n15w045"]
    assert index["parts"]["02"] == {"start": "02-01", "years": [2024, 2025, 2026]}
    assert (index["windDegrees"], index["tileDegrees"], index["everyHours"]) == (0.75, 7.5, 3)
    os.rename(tmp_path / "winds" / "05" / "n15w045.sfwx.gz", tmp_path / "winds" / "05" / "n00w045.sfwx.gz")
    with pytest.raises(ValueError):
        f.finish(str(tmp_path))
