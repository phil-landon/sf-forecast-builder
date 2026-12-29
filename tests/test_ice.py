"""The outlines of the ice on the Baltic (ice_builder)."""

import datetime as dt

import numpy as np
import pytest

from ice_builder import __main__ as ice

LATS, LONS = np.arange(60.005, 62, 0.01), np.arange(20.005, 24, 0.01)


def chart(paint):
    lat, lon = np.meshgrid(LATS, LONS, indexing="ij")
    return np.where(paint(lat, lon), 80.0, 0.0)


def inside(ring, lat, lon):
    hit = False
    for (ay, ax), (by, bx) in zip(ring, ring[-1:] + ring[:-1]):
        if (ay > lat) != (by > lat) and lon < (bx - ax) * (lat - ay) / (by - ay) + ax:
            hit = not hit
    return hit


def areas(grid):
    return ice.build((grid, LATS, LONS, dt.date(2027, 1, 28)), dt.date(2027, 1, 28))["areas"]


def test_a_square_of_ice_is_one_ring_in_place():
    (ring,) = areas(chart(lambda y, x: (y > 61) & (y < 61.5) & (x > 21) & (x < 22)))
    assert sorted(ring) == [[61.0, 21.0], [61.0, 22.0], [61.5, 21.0], [61.5, 22.0]]


def test_open_water_inside_the_ice_stays_open():
    grid = chart(lambda y, x: ~((y > 60.5) & (y < 61.5) & (x > 21) & (x < 23)))
    (ring,) = areas(grid)
    assert not inside(ring, 61.02, 22.03)
    assert inside(ring, 60.22, 22.03) and inside(ring, 61.72, 22.03)
    assert inside(ring, 61.02, 20.53) and inside(ring, 61.02, 23.53)


def test_land_is_not_counted_and_a_speck_is_left_out():
    grid = chart(lambda y, x: (y > 61) & (y < 61.05) & (x > 21) & (x < 21.1))
    assert areas(grid) == []
    grid = np.full(grid.shape, np.nan)
    assert areas(grid) == []


def test_thin_ice_is_no_ice():
    assert areas(np.full((len(LATS), len(LONS)), 9.0)) == []


def test_no_chart_is_an_error_in_winter_and_no_ice_in_summer():
    with pytest.raises(SystemExit):
        ice.build(None, dt.date(2027, 1, 28))
    assert ice.build(None, dt.date(2027, 7, 1))["areas"] == []
