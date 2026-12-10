"""Global 0.1 degree grids: decoding, filling, thinning and averaging.

Every global array here is [rows][cols] with row 0 at 90 S and the last
row at 90 N (1801 rows), and column 0 at 180 W and the last column at
180 E (3601 columns: the last repeats the first, so a tile at the date
line can take its east edge).
"""

import numpy as np

STEP = 0.1
ROWS, COLS = 1801, 3601


def decode_global(grib_bytes):
    """One ECMWF 0.1 degree field as a float32 global array, NaN = none."""
    import eccodes  # only needed when reading real files

    gid = eccodes.codes_new_from_message(grib_bytes)
    try:
        eccodes.codes_set(gid, "missingValue", 1e20)
        ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
        vals = eccodes.codes_get_values(gid).reshape(nj, ni)
        lat1 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
        lon1 = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
        dlon = eccodes.codes_get(gid, "iDirectionIncrementInDegrees")
    finally:
        eccodes.codes_release(gid)
    if (ni, nj) != (COLS - 1, ROWS) or abs(dlon - STEP) > 1e-6:
        raise RuntimeError("Unexpected grid %dx%d step %s" % (ni, nj, dlon))
    vals = np.where(vals > 1e19, np.nan, vals).astype(np.float32)
    return to_standard(vals, lat1, lon1)


def to_standard(vals, lat1, lon1):
    """Flip to south-first rows, roll so 180 W is column 0, and repeat the
    first column at the end."""
    if lat1 > 0:
        vals = vals[::-1]
    first = int(round(((-180 - lon1) % 360) / STEP))
    vals = np.roll(vals, -first, axis=1)
    return np.concatenate([vals, vals[:, :1]], axis=1)


def fill_from_neighbours(vals, cells=1):
    """Missing squares next to ones with values take the mean of those
    neighbours, [cells] squares out. Used for waves on coastal squares the
    wave model calls land. Cautious: sheltered water shows the open-sea
    waves next to it."""
    out = vals.copy()
    for _ in range(cells):
        miss = np.isnan(out)
        if not miss.any():
            break
        p = np.pad(out, 1, constant_values=np.nan)
        stack = np.stack([p[1 + dr:p.shape[0] - 1 + dr, 1 + dc:p.shape[1] - 1 + dc]
                          for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc])
        n = (~np.isnan(stack)).sum(axis=0)
        mean = np.where(n > 0, np.nansum(stack, axis=0) / np.maximum(n, 1), np.nan)
        out = np.where(miss & (n > 0), mean, out)
    return out


def box_mean(vals, half):
    """Mean of each square and its neighbours [half] squares out each way,
    ignoring NaN (NaN where all are NaN). Columns wrap round the world."""
    v = np.nan_to_num(vals[:, :-1].astype(np.float64))
    n = (~np.isnan(vals[:, :-1])).astype(np.float64)

    def smooth(a):
        # rows: clamp at the poles; columns: wrap
        c = np.cumsum(np.pad(a, ((half + 1, half), (0, 0)), mode="edge"), axis=0)
        a = c[2 * half + 1:] - c[:-2 * half - 1]
        w = np.concatenate([a[:, -half - 1:], a, a[:, :half]], axis=1)
        c = np.cumsum(w, axis=1)
        return c[:, 2 * half + 1:] - c[:, :-2 * half - 1]

    s, k = smooth(v), smooth(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(k > 0, s / k, np.nan)
    return np.concatenate([m, m[:, :1]], axis=1).astype(np.float32)


def coarse(vals, degrees, direction=False):
    """A global field on a [degrees] grid (rows 90 S..90 N, columns 180 W..
    180 E inclusive), each point the mean of the 0.1 degree squares round
    it. Directions (degrees) are averaged as unit vectors."""
    k = int(round(degrees / STEP))
    half = k // 2
    if direction:
        r = np.radians(vals)
        s = box_mean(np.sin(r), half)[::k, ::k]
        c = box_mean(np.cos(r), half)[::k, ::k]
        out = np.degrees(np.arctan2(s, c)) % 360
        return np.where(np.isnan(s), np.nan, out).astype(np.float32)
    return box_mean(vals, half)[::k, ::k]


def quantise(vals, scale):
    """Float values to int16 steps of [scale], NaN to -32768."""
    q = np.round(vals / scale)
    return np.where(np.isnan(q), -32768, np.clip(q, -32767, 32767)).astype("<i2")


def square_name(south, west):
    """n50w005 = the square whose south-west corner is 50 N 5 W."""
    return "%s%02d%s%03d" % ("n" if south >= 0 else "s", abs(south),
                             "e" if west >= 0 else "w", abs(west))


def band_tiles(sea, degrees=5):
    """(name, south, west) of every [degrees] tile with some sea."""
    n = int(round(degrees / STEP))
    for south in range(-90, 90, degrees):
        for west in range(-180, 180, degrees):
            r0, c0 = _rc(south, west)
            if sea[r0:r0 + n + 1, c0:c0 + n + 1].any():
                yield square_name(south, west), south, west


def coast_squares(sea, reach=1):
    """(name, south, west) of every 1 degree square that has sea and has
    land within [reach] squares of it (itself included)."""
    n = int(round(1 / STEP))
    rows, cols = 180, 360
    s = sea[:-1, :-1].reshape(rows, n, cols, n)
    any_sea = s.any(axis=(1, 3))
    any_land = (~s).any(axis=(1, 3))
    near = np.zeros_like(any_land)
    for dr in range(-reach, reach + 1):
        for dc in range(-reach, reach + 1):
            shifted = np.roll(any_land, dc, axis=1)
            if dr > 0:
                shifted = np.concatenate([shifted[dr:], np.zeros((dr, cols), bool)])
            elif dr < 0:
                shifted = np.concatenate([np.zeros((-dr, cols), bool), shifted[:dr]])
            near |= shifted
    for r, c in zip(*np.nonzero(any_sea & near)):
        south, west = int(r) - 90, int(c) - 180
        yield square_name(south, west), south, west


def _rc(south, west):
    return int(round((south + 90) / STEP)), int(round((west + 180) / STEP))


def cut(cube, south, west, degrees, stride=1):
    """[times][rows][cols] values of the tile with south-west corner
    (south, west) and size [degrees], every [stride] squares, edges
    included."""
    r0, c0 = _rc(south, west)
    n = int(round(degrees / STEP))
    return cube[:, r0:r0 + n + 1:stride, c0:c0 + n + 1:stride]
