"""The two traffic density sources, downloaded and moved to a fine grid
(0.01 degrees for EMODnet, the World Bank's own 0.005).

EMODnet Human Activities vessel density (Europe)
    Monthly and yearly maps of the time ships spent in each 1 km square,
    from coastal and satellite AIS, in hours per square kilometre per
    month, on a European equal-area grid (EPSG:3035). Updated about once
    a year by EMODnet. We use the newest yearly average of all ship types
    (``vesseldensity_allavg``). CC BY 4.0.

World Bank / IMF global shipping traffic density (worldwide)
    Every AIS position of every ship from January 2015 to
    February 2021, counted in 0.005 degree squares (about 500 m), all
    ship types together ("Global Ship Density"). Made by the IMF's World
    Seaborne Trade Monitoring System for the World Bank. CC BY 4.0. It
    has not been updated since 2021; the quarterly build checks again
    and rebuilds it anyway.

Both are first put in hours of ships' time per square kilometre per
month (a World Bank count divided by the square's area and 74 months),
but they still don't agree: the World Bank file counts far more
positions than one an hour (35 to 50 million in a Dover Strait square,
where EMODnet has about 30 hours a month). So each is then ranked on its
own into a 0-100 index (sfais.py), which is what the files hold.

Leisure boats only (``leisure-emodnet``, ``leisure-worldbank``)
    The same two makers' maps of leisure boats: EMODnet's yearly averages
    for sailing vessels and for pleasure craft, added together, and the
    World Bank's "Ship Density - Leisure". Many small boats carry no AIS,
    so these show less than there is. Their file names are looked up in
    each record's own list of files, and printed.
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

WORLDBANK_URL = (
    "https://datacatalogfiles.worldbank.org/ddh-published/0037580/DR0045406/"
    "shipdensity_global.zip"
)
WORLDBANK_PAGE = "https://datacatalog.worldbank.org/search/dataset/0037580"
WORLDBANK_MONTHS = 74  # January 2015 to February 2021
WORLDBANK_STEP = 0.005  # its own grid (about 550 m), kept

# Years EMODnet itself says are incomplete (2024: satellite AIS lost from
# June). Used only when no newer complete year exists.
EMODNET_SHORT_YEARS = {2024}

# The leisure maps are found by name in each record's list of files.
WORLDBANK_FILES = (
    "https://datacatalogapi.worldbank.org/ddhxext/DatasetView"
    "?dataset_unique_id=0037580"
)
# What each file's name has to hold (any one of the words in each group).
EMODNET_LEISURE = {
    "sailing": (("sailing",), ("avg", "average", "year")),
    "pleasure": (("pleasure",), ("avg", "average", "year")),
}
WORLDBANK_LEISURE = (("leisure",),)

KM_PER_DEGREE = 111.32

CREDITS = {
    "emodnet": [
        "EMODnet Human Activities, Vessel Density Map (Cogea), "
        "https://emodnet.ec.europa.eu, CC BY 4.0. Cut down and coarsened."
    ],
    "worldbank": [
        "Global Shipping Traffic Density, World Bank, from IMF World Seaborne "
        "Trade Monitoring System data (Cerdeiro, Komaromi, Liu and Saeed, "
        "2020), CC BY 4.0. Cut down and coarsened."
    ],
}

CREDITS["leisure-emodnet"] = CREDITS["emodnet"]
CREDITS["leisure-worldbank"] = CREDITS["worldbank"]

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


def emodnet_zip_url() -> str:
    """The yearly averages zip, found in the record's list of attachments
    (the fixed name if the list can't be read)."""
    if os.environ.get("EMODNET_URL"):
        return os.environ["EMODNET_URL"]
    try:
        req = urllib.request.Request(
            EMODNET_API, headers={"Accept": "application/json", "User-Agent": "ais-builder"}
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            items = json.load(r)
        for item in items:
            url = item.get("url", "")
            if url.endswith(EMODNET_ZIP):
                return url
    except (OSError, ValueError) as e:
        print(f"EMODnet attachment list not read ({e}); using the usual name")
    return f"{EMODNET_API}/{EMODNET_ZIP}"


def read_json(url: str):
    req = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "ais-builder"}
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def file_links(found) -> list[tuple[str, str]]:
    """Every (words, address) of a zip or GeoTIFF anywhere in a record's
    JSON. The words are the text beside the address (a resource's name, say)
    and the address's own file name, in small letters."""
    out = []
    if isinstance(found, dict):
        texts = [v for v in found.values() if isinstance(v, str)]
        for v in texts:
            name = v.split("?")[0].rsplit("/", 1)[-1]
            if v.startswith("https://") and name.lower().endswith((".zip", ".tif", ".tiff")):
                beside = [t for t in texts if len(t) < 200 and not t.startswith("http")]
                out.append((" ".join([*beside, name]).lower(), v))
    values = found.values() if isinstance(found, dict) else found if isinstance(found, list) else []
    for v in values:
        out += file_links(v)
    return out


def pick_link(links: list[tuple[str, str]], groups) -> str:
    """The one address whose words hold a word of each group."""
    hits = sorted({u for words, u in links if all(any(w in words for w in g) for g in groups)})
    if len(hits) != 1:
        listed = "\n".join(f"  {u}" for u in sorted({u for _, u in links}))
        raise ValueError(f"{len(hits)} files match {groups}: {hits}\nof these:\n{listed}")
    return hits[0]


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
    counts: bool  # True: World Bank position counts; False: hours/km2/month
    step: float = STEP  # the fine grid, in degrees (the source's own)
    median: bool = False  # clean lone squares before ranking (grid.median_filter)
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
            if self.counts:
                # Mean count in the source's 0.005 degree squares -> hours
                # per km2 per month.
                res = abs(src.transform.a)
                lats = north - self.step * (np.arange(cells) + 0.5)
                area = (res * KM_PER_DEGREE) ** 2 * np.cos(np.radians(lats))
                out /= (np.maximum(area, 1e-6) * WORLDBANK_MONTHS)[:, None].astype("f4")
        out[~np.isfinite(out) | (out < 0)] = 0
        return out


def open_emodnet(work: Path, local: Path | None = None) -> Source:
    z = local or download(emodnet_zip_url(), work / EMODNET_ZIP)
    with zipfile.ZipFile(z) as f:
        names = f.namelist()
    print(f"EMODnet zip holds {len(names)} files: {names[:12]}")
    name, year = pick_year(names)
    print(f"EMODnet: using {name} ({year})")
    src = Source("emodnet", f"/vsizip/{z}/{name}", str(year), counts=False)
    describe(src.path)
    return src


def open_worldbank(work: Path, local: Path | None = None) -> Source:
    z = local or download(os.environ.get("WORLDBANK_URL", WORLDBANK_URL), work / "shipdensity_global.zip")
    with zipfile.ZipFile(z) as f:
        names = [n for n in f.namelist() if n.lower().endswith((".tif", ".tiff"))]
    print(f"World Bank zip holds {names}")
    if not names:
        raise ValueError("no GeoTIFF in the World Bank zip")
    src = Source("worldbank", f"/vsizip/{z}/{sorted(names)[0]}", "2015-01/2021-02", counts=True,
                 step=WORLDBANK_STEP, median=True)
    describe(src.path)
    return src


def _zip_names(z: Path) -> list[str]:
    with zipfile.ZipFile(z) as f:
        return f.namelist()


def open_leisure_emodnet(work: Path, local: Path | None = None) -> Source:
    """Sailing vessels and pleasure craft added up, for the newest complete
    year that both have. ``local``: a folder with ``sailing.zip`` and
    ``pleasure.zip``."""
    if local:
        zips = [local / f"{k}.zip" for k in EMODNET_LEISURE]
    else:
        links = file_links(read_json(EMODNET_API))
        zips = [download(pick_link(links, g), work / f"{k}.zip") for k, g in EMODNET_LEISURE.items()]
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
    return Source("leisure-emodnet", paths[0], str(picked[0][1]), counts=False, also=paths[1:])


def open_leisure_worldbank(work: Path, local: Path | None = None) -> Source:
    z = local or download(pick_link(file_links(read_json(WORLDBANK_FILES)), WORLDBANK_LEISURE),
                          work / "leisure.zip")
    names = [n for n in _zip_names(z) if n.lower().endswith((".tif", ".tiff"))]
    print(f"World Bank leisure zip holds {names}")
    if not names:
        raise ValueError("no GeoTIFF in the World Bank leisure zip")
    src = Source("leisure-worldbank", f"/vsizip/{z}/{sorted(names)[0]}", "2015-01/2021-02",
                 counts=True, step=WORLDBANK_STEP, median=True)
    describe(src.path)
    return src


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
    "worldbank": open_worldbank,
    "leisure-emodnet": open_leisure_emodnet,
    "leisure-worldbank": open_leisure_worldbank,
}

