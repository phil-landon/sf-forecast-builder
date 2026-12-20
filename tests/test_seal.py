import base64
import datetime as dt
import gzip

import numpy as np
import pytest

from ais_builder import sfais
from forecast_builder import models, build, seal
from forecast_builder.sfwx import pack, unpack

from test_build import FakeSource

# A test key only (32 bytes 0..31), never the real one.
TEST_KEY = seal.key_from_text(base64.b64encode(bytes(range(32))).decode())
TEST_PUB = seal.public_bytes(TEST_KEY)
OTHER_PUB = seal.public_bytes(seal.key_from_text(base64.b64encode(bytes(32)).decode()))


def small_file():
    g = {"lat0": 50.0, "lon0": -5.0, "dlat": 0.5, "dlon": 0.5, "rows": 2, "cols": 2}
    cube = np.array([[[1, 2], [3, 4]]], dtype="<i2")
    return pack({"hours": [0], "run": "2026-12-09T12:00:00Z"},
                [("wind_u", "m/s", 0.1, g, cube)])


@pytest.fixture
def with_key(monkeypatch):
    monkeypatch.setenv("SEAL_KEY", base64.b64encode(bytes(range(32))).decode())
    monkeypatch.setattr(seal, "_env_key", [])
    yield
    seal._env_key.clear()


@pytest.fixture
def without_key(monkeypatch):
    monkeypatch.delenv("SEAL_KEY", raising=False)
    monkeypatch.setattr(seal, "_env_key", [])
    yield
    seal._env_key.clear()


def test_sealed_file_checks_good_and_still_reads():
    raw = small_file()
    sealed = seal.seal(raw, TEST_KEY)
    assert len(sealed) == len(raw) + seal.SIZE
    assert sealed.startswith(raw)
    assert seal.check(sealed, [OTHER_PUB, TEST_PUB]) == seal.GOOD
    h, layers = unpack(sealed)  # readers skip the seal
    assert layers["wind_u"][0, 1, 1] == pytest.approx(0.4)


def test_changed_or_cut_files_are_bad_or_unsealed():
    sealed = bytearray(seal.seal(small_file(), TEST_KEY))
    changed = bytearray(sealed)
    changed[20] ^= 1
    assert seal.check(bytes(changed), [TEST_PUB]) == seal.BAD
    sig_changed = bytearray(sealed)
    sig_changed[-1] ^= 1
    assert seal.check(bytes(sig_changed), [TEST_PUB]) == seal.BAD
    # A key the reader doesn't know is not trusted.
    assert seal.check(bytes(sealed), [OTHER_PUB]) == seal.BAD
    # Cut short: the seal is gone, so the file counts as unsealed.
    assert seal.check(bytes(sealed[:-10]), [TEST_PUB]) == seal.NONE
    assert seal.check(small_file(), [TEST_PUB]) == seal.NONE
    assert seal.check(b"", [TEST_PUB]) == seal.NONE


def test_no_key_no_seal(without_key):
    assert seal.env_key() is None
    assert seal.seal(b"abc", None) == b"abc"
    assert "not sealed" in seal.describe(None)


def test_key_text_must_be_32_bytes():
    with pytest.raises(ValueError):
        seal.key_from_text(base64.b64encode(bytes(31)).decode())
    with pytest.raises(ValueError):
        seal.key_from_text("not base64!")


def test_key_text_pasted_by_hand_still_reads():
    text = base64.b64encode(bytes(range(32))).decode()
    assert text.endswith("=")
    for pasted in (text.rstrip("="), " %s\n" % text, text[:20] + "\n" + text[20:]):
        assert seal.public_bytes(seal.key_from_text(pasted)) == TEST_PUB


def test_unreadable_key_warns_and_builds_unsealed(monkeypatch, capsys):
    monkeypatch.setenv("SEAL_KEY", "not a key!")
    monkeypatch.setattr(seal, "_env_key", [])
    assert seal.env_key() is None
    assert "::error::SEAL_KEY can't be read" in capsys.readouterr().out
    assert seal.seal(b"abc", seal.env_key()) == b"abc"


def test_seals_are_the_same_every_time():
    # Ed25519 signatures are deterministic: the app's tests use this file.
    sealed = seal.seal(small_file(), TEST_KEY)
    assert sealed == seal.seal(small_file(), TEST_KEY)
    assert seal.key_id(TEST_PUB).hex() == "56475aa75463474c"


def test_built_files_are_sealed_with_the_key(tmp_path, with_key):
    run = dt.datetime(2026, 12, 9, 12, tzinfo=dt.timezone.utc)
    build.build(str(tmp_path), FakeSource(), run, [0, 3], only_band={"n50w005"},
                workers=1, log=lambda *_: None)
    build.build(str(tmp_path), FakeSource(), run, [0, 3], only_coast={"n45w010"},
                spec=models.ECMWF_COAST, workers=1, log=lambda *_: None)
    files = [tmp_path / "main" / "world" / "r1" / "f000.sfwx.gz",
             tmp_path / "main" / "band" / "n50w005.h48.sfwx.gz",
             tmp_path / "coast" / "coast" / "n45w010.sfwx.gz"]
    for f in files:
        raw = gzip.decompress(f.read_bytes())
        assert seal.check(raw, [TEST_PUB]) == seal.GOOD, f
        unpack(raw)


def test_traffic_files_are_sealed_with_the_key(with_key):
    g = np.arange(12, dtype="u1").reshape(3, 4)
    data = sfais.pack({"north": 55, "west": -5, "step": 0.01, "source": "x"}, g)
    assert seal.check(gzip.decompress(data), [TEST_PUB]) == seal.GOOD
    h, back = sfais.unpack(data)
    np.testing.assert_array_equal(back, g)


def test_built_files_unsealed_without_a_key(tmp_path, without_key):
    run = dt.datetime(2026, 12, 9, 12, tzinfo=dt.timezone.utc)
    build.build(str(tmp_path), FakeSource(), run, [0], only_band={"n50w005"},
                only_coast=set(), world=False, workers=1, log=lambda *_: None)
    raw = gzip.decompress((tmp_path / "main" / "band" / "n50w005.h48.sfwx.gz").read_bytes())
    assert seal.check(raw, [TEST_PUB]) == seal.NONE
