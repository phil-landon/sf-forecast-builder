"""Temporary check: does a raster hold counts, or numbers given out in order?"""
import sys, zipfile, urllib.request
from pathlib import Path
import numpy as np, rasterio
from rasterio.windows import from_bounds
from rasterio.warp import reproject, Resampling
from ais_builder import sources as s
work = Path("work")
def ranks(a): return np.argsort(np.argsort(a))
def look(key, zname, em_names):
    z = work / zname
    tif = [n for n in zipfile.ZipFile(z).namelist() if n.lower().endswith(".tif")][0]
    with rasterio.open(f"/vsizip/{z}/{tif}") as src:
        print("==", key, "overviews", src.overviews(1), "tags", src.tags(), src.tags(1), src.descriptions)
        for name, box in (("Channel", (-7, 48.5, 3, 51.5)), ("Med", (3, 38, 13, 43)), ("Caribbean", (-70, 10, -60, 18)), ("Sydney", (150, -36, 155, -32))):
            w = from_bounds(*box, src.transform).round_offsets().round_lengths()
            a = src.read(1, window=w).astype("i8")
            tr = src.window_transform(w)
            nz = a[a > 0]
            d = np.diff(a, axis=1)[(a[:, 1:] > 0) & (a[:, :-1] > 0)]
            u = np.unique(nz)
            rows = np.nonzero(a > 0)[0]
            print(f"{key} {name}: {nz.size} squares, {u.size} different values, range {nz.min()}-{nz.max()}, "
                  f"neighbours 1 or 2 apart {np.mean(np.abs(d) <= 2):.2f}, value rank v row {np.corrcoef(ranks(nz), rows)[0,1]:.2f}")
            if name in ("Channel", "Med"):
                tot = np.zeros(a.shape, "f4")
                for n in em_names:
                    zz = s.download(s.emodnet_zip_url(n), work / n)
                    t, _ = s.pick_year(zipfile.ZipFile(zz).namelist())
                    out = np.zeros(a.shape, "f4")
                    with rasterio.open(f"/vsizip/{zz}/{t}") as e:
                        reproject(rasterio.band(e, 1), out, src_nodata=e.nodata, dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=0, resampling=Resampling.nearest)
                    tot += np.maximum(out, 0)
                m = (a > 0) & (tot > 0)
                print(f"   agreement of rank with the other map where both have boats: {np.corrcoef(ranks(a[m]), ranks(tot[m]))[0,1]:.2f}; "
                      f"other map's median where this has something {np.median(tot[a > 0]):.3g}, nothing {np.median(tot[(a == 0) & (tot > 0)]):.3g}")
    # the makers' own note
key = sys.argv[1]
if key == "worldbank": look(key, "shipdensity_global.zip", [s.EMODNET_ZIP])
if key == "leisure-worldbank":
    look(key, "ShipDensity_Leisure.zip", list(s.EMODNET_LEISURE_ZIPS))
    for u in ("DR0045407/readme_ddh.txt", "DR0084213/readme.txt"):
        try: print(u, urllib.request.urlopen("https://datacatalogfiles.worldbank.org/ddh-published/0037580/" + u, timeout=60).read().decode("utf8", "replace"))
        except Exception as e: print(u, e)
