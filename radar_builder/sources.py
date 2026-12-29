"""Where the radar pictures come from.

Each region is one weather office's own picture, never mixed with another's:

- uk: the Met Office's UK radar composite, 1 km, a picture every 15 minutes.
- us, us-alaska, us-hawaii, us-caribbean: NOAA's MRMS, about 1 km (Hawaii 0.5),
  a picture every 2 minutes.

Both are open copies on Amazon S3 that need no account. A picture is read as
rain in mm an hour on this builder's own grid of latitude and longitude: row 0
in the south, NaN where no radar looks.
"""

import datetime as dt
import gzip
import io
import re
import urllib.parse
import urllib.request

import numpy as np

UTC = dt.timezone.utc

MET_OFFICE = "https://met-office-radar-obs-data.s3.eu-west-2.amazonaws.com/"
NOAA = "https://noaa-mrms-pds.s3.amazonaws.com/"

UK_CREDIT = ("Contains Met Office radar data, British Crown copyright, the Met Office, "
             "licensed under CC BY-SA 4.0. Changed: put on another grid, and moved on "
             "along its way for the times after the last picture. This file is under "
             "the same licence. The Met Office does not endorse this product.")
US_CREDIT = ("NOAA Multi-Radar/Multi-Sensor System (MRMS). Changed: put on another grid, "
             "and moved on along its way for the times after the last picture. NOAA does "
             "not endorse this product.")


def fetch(url, tries=3):
    for left in reversed(range(tries)):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError:
            if not left:
                raise


class Grid:
    """Squares [step] degrees wide from the south west corner."""

    def __init__(self, south, west, rows, cols, step):
        self.south, self.west, self.rows, self.cols, self.step = south, west, rows, cols, step

    @property
    def lats(self):
        return self.south + (np.arange(self.rows) + 0.5) * self.step

    @property
    def lons(self):
        return self.west + (np.arange(self.cols) + 0.5) * self.step


def mean_known(parts):
    """The mean of the arrays in [parts], without those that are NaN."""
    total, known = 0, 0
    for p in parts:
        ok = ~np.isnan(p)
        total, known = total + np.where(ok, p, 0), known + ok
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(known > 0, total / known, np.nan).astype(np.float32)


class Region:
    """One office's picture of one part of the world. [wide] fine squares go side
    by side into one square of its overview."""

    def __init__(self, key, grid, wide, bucket, folder, name, read, credit, licence):
        self.key, self.grid, self.wide = key, grid, wide
        self.bucket, self.folder, self.name, self.read = bucket, folder, name, read
        self.credit, self.licence = credit, licence

    def pictures(self, now, back=dt.timedelta(hours=2), get=fetch):
        """{time: address} of the pictures of the last [back], from the bucket's list."""
        out = {}
        for day in sorted({(now - back).date(), now.date()}):
            prefix, after = day.strftime(self.folder), None
            while True:
                q = {"list-type": "2", "prefix": prefix}
                if after:
                    q["start-after"] = after
                text = get(self.bucket + "?" + urllib.parse.urlencode(q)).decode()
                keys = re.findall(r"<Key>([^<]+)</Key>", text)
                for key in keys:
                    m = re.search(self.name, key)
                    if m:
                        t = dt.datetime.strptime("".join(m.groups()), "%Y%m%d%H%M").replace(tzinfo=UTC)
                        if now - back <= t <= now + dt.timedelta(minutes=5):
                            out[t] = self.bucket + key
                if not keys or "<IsTruncated>true" not in text:
                    break
                after = keys[-1]
        return out

    def picture(self, url, get=fetch):
        return self.read(get(url), self.grid)


def read_uk(data, grid):
    """The Met Office's ODIM HDF5 file, on [grid]."""
    import h5py
    import pyproj

    with h5py.File(io.BytesIO(data)) as f:
        rain = f["dataset1/data1/data"][:].astype(np.float32)
        what, where = f["dataset1/data1/what"].attrs, f["where"].attrs
        if what["quantity"] != b"RATE":
            raise ValueError("Not a picture of rain: %r" % what["quantity"])
        none = rain == what["nodata"]
        rain = np.where(rain == what["undetect"], 0, rain * what["gain"] + what["offset"])
        rain[none] = np.nan
        there = pyproj.Transformer.from_crs(4326, where["projdef"].decode(), always_xy=True)
        x0, y0 = there.transform(where["UL_lon"], where["UL_lat"])
        dx, dy = float(where["xscale"]), float(where["yscale"])
    lon, lat = np.meshgrid(grid.lons, grid.lats)
    parts = []
    # Four places in each square, as the picture's own squares are smaller.
    for a in (-0.25, 0.25):
        for b in (-0.25, 0.25):
            x, y = there.transform(lon + a * grid.step, lat + b * grid.step)
            col, row = np.floor((x - x0) / dx).astype(int), np.floor((y0 - y) / dy).astype(int)
            inside = (row >= 0) & (col >= 0) & (row < rain.shape[0]) & (col < rain.shape[1])
            parts.append(np.where(inside, rain[row.clip(0, rain.shape[0] - 1),
                                               col.clip(0, rain.shape[1] - 1)], np.nan))
    return mean_known(parts)


def read_us(data, grid):
    """NOAA's gzipped GRIB2 file, whose squares fit whole into those of [grid]."""
    import eccodes

    h = eccodes.codes_new_from_message(gzip.decompress(data))
    try:
        ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
        north = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees")
        west = (eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees") + 180) % 360 - 180
        own = eccodes.codes_get(h, "iDirectionIncrementInDegrees")
        rain = eccodes.codes_get_values(h).reshape(nj, ni).astype(np.float32)[::-1]
    finally:
        eccodes.codes_release(h)
    # Below 0: no radar there, or no answer from it.
    rain = np.where(rain < 0, np.nan, rain)
    n = round(grid.step / own)
    south = north - (nj - 1) * own
    if (n * grid.rows, n * grid.cols) != rain.shape or \
            abs(south - own / 2 - grid.south) > own / 4 or abs(west - own / 2 - grid.west) > own / 4:
        raise ValueError("The picture's grid has changed: %s from %.3f, %.3f by %s"
                         % (rain.shape, south, west, own))
    return mean_known([rain[i::n, j::n] for i in range(n) for j in range(n)])


def _us(key, place, grid, wide):
    return Region(key, grid, wide, NOAA, place + "/PrecipRate_00.00/%Y%m%d/",
                  r"PrecipRate_00\.00_(\d{8})-(\d{4})\d\d\.grib2\.gz$", read_us, US_CREDIT,
                  "https://registry.opendata.aws/noaa-mrms-pds/")


REGIONS = [
    Region("uk", Grid(45.0, -15.0, 800, 1000, 0.02), 5, MET_OFFICE, "radar/%Y/%m/%d/",
           r"/(\d{8})(\d{4})_ODIM_ng_radar_rainrate_composite_1km_UK\.h5$", read_uk, UK_CREDIT,
           "https://creativecommons.org/licenses/by-sa/4.0/"),
    _us("us", "CONUS", Grid(20.0, -130.0, 1750, 3500, 0.02), 10),
    _us("us-alaska", "ALASKA", Grid(50.0, -176.0, 1100, 2500, 0.02), 10),
    _us("us-hawaii", "HAWAII", Grid(15.0, -164.0, 550, 650, 0.02), 5),
    _us("us-caribbean", "CARIB", Grid(10.0, -90.0, 750, 1500, 0.02), 5),
]
