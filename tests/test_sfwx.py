import numpy as np
import pytest

from forecast_builder.sfwx import MISSING, delta_rows, pack, undelta_rows, unpack


def test_delta_round_trip_with_missing_squares():
    rng = np.random.default_rng(1)
    a = rng.integers(-500, 500, size=(3, 4, 7)).astype("<i2")
    a[0, 1, 2] = MISSING
    a[2, 3, :3] = MISSING
    np.testing.assert_array_equal(undelta_rows(delta_rows(a)), a)


def test_delta_refuses_changes_too_big():
    a = np.array([[[-32000, 32000]]], dtype="<i2")
    with pytest.raises(ValueError):
        delta_rows(a)


def test_pack_and_unpack():
    g = {"lat0": 50.0, "lon0": -5.0, "dlat": 0.5, "dlon": 0.5, "rows": 2, "cols": 3}
    cube = np.array([[[1, 2, 3], [4, MISSING, 6]], [[7, 8, 9], [10, 11, 12]]], dtype="<i2")
    data = pack({"hours": [0, 3], "run": "x"}, [("wind_u", "m/s", 0.1, g, cube)])
    h, layers = unpack(data)
    assert h["hours"] == [0, 3] and h["layers"][0]["encoding"] == "delta"
    assert np.isnan(layers["wind_u"][0, 1, 1])
    assert layers["wind_u"][1, 1, 2] == pytest.approx(1.2)


def test_pack_checks_shapes():
    g = {"lat0": 0.0, "lon0": 0.0, "dlat": 1.0, "dlon": 1.0, "rows": 2, "cols": 2}
    with pytest.raises(ValueError):
        pack({"hours": [0]}, [("a", "m", 1, g, np.zeros((2, 2, 2), "<i2"))])
    with pytest.raises(ValueError):
        pack({"hours": [0]}, [("a", "m", 1, g, np.zeros((1, 3, 2), "<i2"))])


def test_unpack_rejects_other_files():
    with pytest.raises(ValueError):
        unpack(b"PK\x03\x04rest")
