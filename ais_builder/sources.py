"""The traffic density sources, downloaded and moved to a fine grid of
0.01 degrees.

EMODnet Human Activities vessel density (Europe)
    Monthly and yearly maps of the time ships spent in each 1 km square,
    from coastal and satellite AIS, in hours per square kilometre per
    month, on a European equal-area grid (EPSG:3035). Updated about once
    a year by EMODnet. We use the newest yearly average of all ship types
    (``vesseldensity_allavg``). CC BY 4.0.

Leisure boats only (``leisure-emodnet``)
    EMODnet's yearly averages for sailing vessels and for pleasure craft,
    added together. Many small boats carry no AIS, so it shows less than
    there is. Indexed by their hours, not ranked (sfais.py says why).

Not used: World Bank / IMF global shipping traffic density
    A worldwide map of ship positions, 2015 to 2021, built here until
    December 2026. Its files don't hold what they say. Read square by
    square: its leisure file is the serial numbers of two kinds of boat
    added together (1, 2, 3... from the south, in all 2,899,870 squares),
    its oil and gas file those of five. One kind in its fishing file and
    about twenty in its commercial file have serial numbers too, mixed
    with the counts of the rest. Its all-ships file is the five added up.
    So a square's figure mostly told how far north it was: no square south
    of the equator came out among the busiest. The counts of the numbered kinds are not
    in the files, so it can't be repaired.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .grid import STEP, TILE_DEG

EMODNET_RECORD = "0f2f3ff1-30ef-49e1-96e7-8ca78d58a07c"
EMODNET_API = (
    "https://ows.emodnet-humanactivities.eu/geonetwork/srv/api/records/"
    f"{EMODNET_RECORD}/attachments"
)
EMODNET_ZIP = "EMODnet_HA_Vessel_Density_allAvg.zip"

# Years EMODnet itself says are incomplete (2024: satellite AIS lost from
# June). Used only when no newer complete year exists.
EMODNET_SHORT_YEARS = {2024}

# Leisure boats: EMODnet's ship types 4 (sailing) and 5 (pleasure craft).
EMODNET_LEISURE_ZIPS = (
    "EMODnet_HA_Vessel_Density_04Avg.zip",
    "EMODnet_HA_Vessel_Density_05Avg.zip",
)

CREDITS = {
    "emodnet": [
        "EMODnet Human Activities, Vessel Density Map (Cogea), "
        "https://emodnet.ec.europa.eu, CC BY 4.0. Cut down and coarsened."
    ],
}

CREDITS["leisure-emodnet"] = CREDITS["emodnet"]

LICENCE = "https://creativecommons.org/licenses/by/4.0/"


def download(url: str, dest: Path, tries: int = 4) -> Path:
    """Downloads ``url`` to ``dest`` (kept if already there)."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ais-builder"})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            part.rename(dest)
            return dest
        except OSError as e:
            if attempt == tries - 1:
                raise
            print(f"download failed ({e}), trying again")
            time.sleep(10 * (attempt + 1))
    return dest


def emodnet_zip_url(name: str = EMODNET_ZIP) -> str:
    """A yearly averages zip, found in the record's list of attachments
    (the fixed address if the list can't be read)."""
    if name == EMODNET_ZIP and os.environ.get("EMODNET_URL"):
        return os.environ["EMODNET_URL"]
    try:
        req = urllib.request.Request(
            EMODNET_API, headers={"Accept": "application/json", "User-Agent": "ais-builder"}
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            items = json.load(r)
        for item in items:
            url = item.get("url", "")
            if url.endswith("/" + name):
                return url
    except (OSError, ValueError) as e:
        print(f"EMODnet attachment list not read ({e}); using the usual name")
    return f"{EMODNET_API}/{name}"


def pick_year(names: list[str], among: set[int] | None = None) -> tuple[str, int]:
    """The GeoTIFF of the newest complete year among ``names`` (only the
    years ``among``, when given)."""
    years = {}
    for n in names:
        if not n.lower().endswith((".tif", ".tiff")):
            continue
        found = [int(y) for y in re.findall(r"(20\d\d)", Path(n).name)]
        if found and (among is None or max(found) in among):
            years[n] = max(found)
    if not years:
        raise ValueError(f"no yearly GeoTIFF in {names[:20]}")
    full = [y for y in years.values() if y not in EMODNET_SHORT_YEARS]
    use = max(full) if full else max(years.values())
    name = sorted(n for n, y in years.items() if y == use)[0]
    return name, use


@dataclass
class Source:
    key: str
    path: str  # what rasterio opens (may be /vsizip/...)
    period: str
    step: float = STEP  # the fine grid, in degrees (the source's own)
    median: bool = False  # clean lone squares before ranking (grid.median_filter)
    by_hours: bool = False  # indexed by hours, not by rank (sfais.hours_table)
    also: list[str] = field(default_factory=list)  # rasters added to ``path``

    @property
    def header(self) -> dict:
        return {
            "source": self.key,
            "period": self.period,
            "units": "hours per km2 per month",
            "credits": CREDITS[self.key],
            "licence": LICENCE,
        }

    def bounds(self) -> tuple[float, float, float, float]:
        """(south, west, north, east) in degrees."""
        import rasterio
        from rasterio.warp import transform_bounds

        with rasterio.open(self.path) as src:
            w, s, e, n = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=41)
        return (max(s, -90), max(w, -180), min(n, 90), min(e, 180))

    def band(self, north: int) -> np.ndarray:
        """Hours per km2 per month on the ``step`` grid, a tile's height
        of rows from ``north``, all the way round from 180 W, ``path`` and
        ``also`` added up. Outside the data: 0."""
        out = self._read(self.path, north)
        for more in self.also:
            out += self._read(more, north)
        return out

    def _read(self, path: str, north: int) -> np.ndarray:
        import rasterio
        from rasterio.transform import from_origin
        from rasterio.warp import Resampling, reproject

        cells, cols = round(TILE_DEG / self.step), round(360 / self.step)
        out = np.full((cells, cols), np.nan, dtype="f4")
        with rasterio.open(path) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=out,
                src_nodata=src.nodata,
                dst_transform=from_origin(-180, north, self.step, self.step),
                dst_crs="EPSG:4326",
                dst_nodata=np.nan,
                resampling=Resampling.average,
                num_threads=os.cpu_count() or 1,
            )
        out[~np.isfinite(out) | (out < 0)] = 0
        return out


def open_emodnet(work: Path, local: Path | None = None) -> Source:
    z = local or download(emodnet_zip_url(), work / EMODNET_ZIP)
    with zipfile.ZipFile(z) as f:
        names = f.namelist()
    print(f"EMODnet zip holds {len(names)} files: {names[:12]}")
    name, year = pick_year(names)
    print(f"EMODnet: using {name} ({year})")
    src = Source("emodnet", f"/vsizip/{z}/{name}", str(year))
    describe(src.path)
    return src


def _zip_names(z: Path) -> list[str]:
    with zipfile.ZipFile(z) as f:
        return f.namelist()


def open_leisure_emodnet(work: Path, local: Path | None = None) -> Source:
    """Sailing vessels and pleasure craft added up, for the newest complete
    year that both have. ``local``: a folder with both zips."""
    zips = [local / n if local else download(emodnet_zip_url(n), work / n)
            for n in EMODNET_LEISURE_ZIPS]
    names = [_zip_names(z) for z in zips]
    for z, n in zip(zips, names):
        print(f"{z.name} holds {len(n)} files: {n[:12]}")
    years = []
    for listed in names:
        tifs = [n for n in listed if n.lower().endswith((".tif", ".tiff"))]
        years.append({max(int(y) for y in found) for n in tifs
                      if (found := re.findall(r"(20\d\d)", Path(n).name))})
    picked = [pick_year(n, among=set.intersection(*years)) for n in names]
    print(f"EMODnet leisure: using {picked}")
    paths = [f"/vsizip/{z}/{n}" for z, (n, _) in zip(zips, picked)]
    for p in paths:
        describe(p)
    return Source("leisure-emodnet", paths[0], str(picked[0][1]), also=paths[1:],
                  by_hours=True)


# Places to print raw values at, to check a source's units and its land
# and missing-data values: (name, lat, lon).
PROBES = [
    ("Paris (land)", 48.8566, 2.3522),
    ("Dover Strait lane", 51.03, 1.47),
    ("Solent", 50.77, -1.30),
    ("mid-Channel", 49.9, -2.5),
    ("Biscay open sea", 46.0, -6.0),
]


def describe(path: str) -> None:
    """Prints a raster's type, missing-data value and raw values at PROBES."""
    import rasterio
    from rasterio.warp import transform

    with rasterio.open(path) as src:
        print(f"{path}: {src.width} x {src.height}, {src.dtypes[0]}, "
              f"nodata {src.nodata}, crs {src.crs}, bounds {tuple(round(b, 3) for b in src.bounds)}")
        xs, ys = transform("EPSG:4326", src.crs, [p[2] for p in PROBES], [p[1] for p in PROBES])
        for (name, _, _), x, y in zip(PROBES, xs, ys):
            r, c = src.index(x, y)
            if 0 <= r < src.height and 0 <= c < src.width:
                win = rasterio.windows.Window(max(c - 2, 0), max(r - 2, 0), 5, 5)
                vals = src.read(1, window=win)
                print(f"  {name}: {vals.ravel().tolist()}")


OPENERS = {
    "emodnet": open_emodnet,
    "leisure-emodnet": open_leisure_emodnet,
}

