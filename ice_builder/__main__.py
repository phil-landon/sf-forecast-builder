"""Where there is ice on the Baltic, as one small file of outlines.

The Finnish Meteorological Institute draws an ice chart of the Baltic each day
in winter. Copernicus Marine gives it out as a 1 km grid
(SEAICE_BAL_SEAICE_L4_NRT_OBSERVATIONS_011_004), free, also for commercial use,
with credit. A phone needs only its outline: where at least a tenth of the sea
is ice ("very open ice" on a chart, already too much for most pleasure boats).

ice.json:
  {"format": 1, "day": "2027-01-28", "source": "...", "credit": "...",
   "areas": [[[lat, lon], ...], ...]}
Each area is one ring. Open water inside the ice is joined to the outside by a
cut with no width, so an even-odd or winding test of the ring is right there too.
In summer, when there is no chart, "areas" is empty and "day" is today's.

  python -m ice_builder OUT_DIR

Needs COPERNICUSMARINE_SERVICE_USERNAME and _PASSWORD.
"""

import datetime as dt
import json
import os
import sys

import numpy as np

DATASET, VARIABLE = "FMI-BAL-SEAICE_CONC-L4-NRT-OBS", "ice_concentration"
CREDIT = ("Generated using E.U. Copernicus Marine Service Information, Baltic Sea "
          "- Sea Ice Concentration and Thickness Charts "
          "(SEAICE_BAL_SEAICE_L4_NRT_OBSERVATIONS_011_004). The ice has been "
          "redrawn as simple outlines.")
SOURCE = "Finnish Meteorological Institute, Copernicus Marine"
# Percent of the sea.
ICE = 10
# Degrees of latitude and longitude of one square of the outline (about 3 nm).
CELL = (0.05, 0.1)
# Fewer squares than this are left out, and so is as little open water.
FEWEST = 3
# A chart older than this is no use.
OLDEST = dt.timedelta(days=4)
# Months that can have no charts.
SUMMER = range(5, 12)


def squares(ice, lats, lons):
    """(mask, north, west): the squares, from the north west corner, of whose
    sea at least half is ice. [ice] is percent, NaN on land."""
    ice, lats, lons = np.asarray(ice, float), np.asarray(lats), np.asarray(lons)
    north = np.ceil(lats.max() / CELL[0]) * CELL[0]
    west = np.floor(lons.min() / CELL[1]) * CELL[1]
    r = np.floor((north - lats) / CELL[0] + 1e-9).astype(int)
    c = np.floor((lons - west) / CELL[1] + 1e-9).astype(int)
    shape = (r.max() + 1, c.max() + 1)
    at = (r[:, None] * shape[1] + c[None, :]).ravel()
    sea = np.bincount(at, (~np.isnan(ice)).ravel(), shape[0] * shape[1])
    iced = np.bincount(at, (np.nan_to_num(ice) >= ICE).ravel(), shape[0] * shape[1])
    return ((sea > 0) & (iced * 2 >= sea)).reshape(shape), float(north), float(west)


def joined(ring, hole):
    """[ring] with [hole] cut out of it, by a line there and back."""
    a, b = np.asarray(ring), np.asarray(hole)
    apart = ((a[:, None] - b[None]) ** 2).sum(-1)
    i, j = np.unravel_index(apart.argmin(), apart.shape)
    return ring[:i + 1] + hole[j:] + hole[:j + 1] + ring[i:]


def straighter(ring, slack=0.8):
    """[ring] (in squares) without the points within [slack] of a straight line.
    The steps of a slanting edge are 0.7 off it."""
    keep, todo = {0, len(ring) - 1}, [(0, len(ring) - 1)]
    p = np.asarray(ring, float)
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        a, d = p[i], p[j] - p[i]
        q = p[i + 1:j] - a
        long = (d ** 2).sum()
        t = np.clip(q @ d / long, 0, 1) if long else np.zeros(len(q))
        off = np.hypot(*(q - t[:, None] * d).T)
        k = int(off.argmax())
        if off[k] > slack:
            keep.add(i + 1 + k)
            todo += [(i, i + 1 + k), (i + 1 + k, j)]
    return [ring[k] for k in sorted(keep)]


def outlines(mask, north, west):
    """The ice in [mask] as rings of [lat, lon]."""
    from rasterio import features
    from scipy import ndimage

    corners = np.ones((3, 3))
    for value, joins in ((True, None), (False, corners)):
        blobs, n = ndimage.label(mask == value, joins)
        small = np.flatnonzero(np.bincount(blobs.ravel(), minlength=n + 1) < FEWEST)
        mask = np.where(np.isin(blobs, small[small > 0]), not value, mask)
    out = []
    for shape, value in features.shapes(mask.astype(np.uint8), connectivity=4):
        if not value:
            continue
        rings = [straighter([tuple(p) for p in r]) for r in shape["coordinates"]]
        ring = rings[0][:-1]
        for hole in rings[1:]:
            if len(hole) > 3:
                ring = joined(ring, hole[:-1])
        if len(ring) > 2:
            out.append([[round(north - y * CELL[0], 2), round(west + x * CELL[1], 2)]
                        for x, y in ring])
    return sorted(out, key=lambda r: (-len(r), r))


def latest():
    """(ice in percent, lats, lons, day) of the newest chart, or None if no
    chart was drawn lately."""
    import copernicusmarine  # only needed for real builds

    since = dt.datetime.now(dt.timezone.utc) - OLDEST
    ds = copernicusmarine.open_dataset(dataset_id=DATASET, variables=[VARIABLE])
    try:
        last = ds.isel(time=-1)
        day = dt.datetime.fromisoformat(str(last["time"].values)[:19]).replace(tzinfo=dt.timezone.utc)
        print("The newest chart is of", day.isoformat())
        if day < since:
            return None
        lat, lon = [n for n in ds.dims if n.startswith("lat")][0], [n for n in ds.dims if n.startswith("lon")][0]
        ice = last[VARIABLE].transpose(lat, lon).values.astype(float)
        print("percent of ice: %s to %s, %d squares of sea" % (
            np.nanmin(ice), np.nanmax(ice), np.isfinite(ice).sum()))
        return np.where(ice < 0, np.nan, ice), ds[lat].values, ds[lon].values, day.date()
    finally:
        ds.close()


def build(chart, today):
    """The file's contents. No chart outside the summer is an error: an empty
    file would say that the ice has gone."""
    if chart is None:
        if today.month not in SUMMER:
            sys.exit("No new ice chart, in a month that should have one")
        areas, day = [], today
    else:
        ice, lats, lons, day = chart
        areas = outlines(*squares(ice, lats, lons))
    return {"format": 1, "day": day.isoformat(), "source": SOURCE, "credit": CREDIT, "areas": areas}


def main(args):
    if len(args) != 1:
        sys.exit(__doc__)
    made = build(latest(), dt.datetime.now(dt.timezone.utc).date())
    os.makedirs(args[0], exist_ok=True)
    text = json.dumps(made, separators=(",", ":"))
    with open(os.path.join(args[0], "ice.json"), "w", encoding="utf-8") as f:
        f.write(text)
    print("%s: %d areas, %d points, %d bytes" % (
        made["day"], len(made["areas"]), sum(map(len, made["areas"])), len(text)))


if __name__ == "__main__":
    main(sys.argv[1:])
