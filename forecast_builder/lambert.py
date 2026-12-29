"""Moves fields from a Lambert conformal grid (squares of so many metres,
as HRRR and HARMONIE use) onto a regular latitude and longitude grid.

Each regular point takes the four model points round it, weighted by how
near they are (bilinear); points outside the model's area get no value.
The models give wind along their own grid's rows and columns, which lean
away from east and north the further a place is from the grid's middle
line, so the wind is turned to true east and north as well.
"""

import numpy as np

EARTH = 6371229.0  # metres: the round earth both models use


class Lambert:
    """A model's own grid, with one standard parallel [parallel] and its
    middle line at [middle] east. (lat1, lon1) is the first point, at the
    south-west corner; [metres] between points."""

    def __init__(self, parallel, middle, lat1, lon1, metres, nx, ny, radius=EARTH):
        self.n = np.sin(np.radians(parallel))
        self.middle = middle
        self._f = (radius * np.cos(np.radians(parallel))
                   * np.tan(np.pi / 4 + np.radians(parallel) / 2) ** self.n / self.n)
        self.metres, self.nx, self.ny = metres, nx, ny
        self.x1, self.y1 = self._xy(lat1, lon1)

    def lean(self, lon):
        """How far the grid leans at [lon], in radians."""
        d = (np.asarray(lon, dtype=np.float64) - self.middle + 180) % 360 - 180
        return self.n * np.radians(d)

    def _xy(self, lat, lon):
        rho = self._f / np.tan(np.pi / 4 + np.radians(np.asarray(lat, dtype=np.float64)) / 2) ** self.n
        a = self.lean(lon)
        return rho * np.sin(a), -rho * np.cos(a)

    def col_row(self, lat, lon):
        """(column, row) of a place on the model's grid, with fractions."""
        x, y = self._xy(lat, lon)
        return (x - self.x1) / self.metres, (y - self.y1) / self.metres


def from_grib(gid):
    """The Lambert grid of an open GRIB message."""
    import eccodes

    def get(k):
        return eccodes.codes_get(gid, k)

    if get("gridType") != "lambert" or get("Latin1InDegrees") != get("Latin2InDegrees"):
        raise RuntimeError("Unexpected kind of grid: %s" % get("gridType"))
    if get("iScansNegatively") or not get("jScansPositively"):
        raise RuntimeError("Unexpected order of the grid's points")
    return Lambert(get("Latin1InDegrees"), get("LoVInDegrees"),
                   get("latitudeOfFirstGridPointInDegrees"),
                   get("longitudeOfFirstGridPointInDegrees"),
                   get("DxInMetres"), get("Nx"), get("Ny"), get("radius"))


def decode(raw):
    """(values [ny][nx] with south first and NaN for none, Lambert grid,
    True if winds follow the grid) of one GRIB message."""
    import eccodes

    gid = eccodes.codes_new_from_message(raw)
    try:
        eccodes.codes_set(gid, "missingValue", 1e20)
        g = from_grib(gid)
        vals = eccodes.codes_get_values(gid).reshape(g.ny, g.nx)
        along_grid = bool(eccodes.codes_get(gid, "uvRelativeToGrid"))
    finally:
        eccodes.codes_release(gid)
    return np.where(vals > 1e19, np.nan, vals).astype(np.float32), g, along_grid


class Mover:
    """Moves fields from [source] (a Lambert) to places at [lat], [lon]
    (arrays of one shape). Worked out once and used for every field."""

    def __init__(self, source, lat, lon):
        lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
        c, r = source.col_row(lat, lon)
        self.inside = (c >= 0) & (r >= 0) & (c <= source.nx - 1) & (r <= source.ny - 1)
        c0 = np.clip(np.floor(c), 0, source.nx - 2).astype(np.int32)
        r0 = np.clip(np.floor(r), 0, source.ny - 2).astype(np.int32)
        self._fc = np.clip(c - c0, 0, 1).astype(np.float32)
        self._fr = np.clip(r - r0, 0, 1).astype(np.float32)
        self._at = r0 * source.nx + c0
        self._nx = source.nx
        a = source.lean(lon)
        self._cos, self._sin = np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)

    @classmethod
    def to_grid(cls, source, g):
        lat = g.lat0 + g.step * np.arange(g.rows)
        lon = g.lon0 + g.step * np.arange(g.cols)
        return cls(source, *np.meshgrid(lat, lon, indexing="ij"))

    def move(self, vals):
        """[vals] (the model's [ny][nx]) at the places; NaN outside."""
        v, at = vals.ravel(), self._at
        low = v[at] * (1 - self._fc) + v[at + 1] * self._fc
        high = v[at + self._nx] * (1 - self._fc) + v[at + self._nx + 1] * self._fc
        out = low * (1 - self._fr) + high * self._fr
        return np.where(self.inside, out, np.nan).astype(np.float32)

    def move_wind(self, u, v, along_grid=True):
        """(east, north) wind at the places from the model's two parts."""
        u, v = self.move(u), self.move(v)
        if not along_grid:
            return u, v
        return u * self._cos + v * self._sin, v * self._cos - u * self._sin
