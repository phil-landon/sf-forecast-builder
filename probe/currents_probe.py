"""Temporary diagnostic: Copernicus currents at a few Channel points,
read straight from Copernicus Marine, each variable on its own."""
import numpy as np
import copernicusmarine as cm

PTS = [(49.40, -2.79), (49.75, -2.30), (50.20, -1.50)]
KN = 1.943844
SETS = [
    ("glo", "cmems_mod_glo_phy_anfc_merged-uv_PT1H-i", ["uo", "vo", "utide", "vtide", "utotal", "vtotal"]),
    ("nws", "cmems_mod_nws_phy-cur_anfc_1.5km-2D_PT1H-i", ["uo", "vo"]),
]
for key, name, var in SETS:
    try:
        ds = cm.open_dataset(dataset_id=name, variables=var,
                             minimum_latitude=49.2, maximum_latitude=50.4,
                             minimum_longitude=-3.0, maximum_longitude=-1.3,
                             start_datetime="2026-12-10T12:00:00",
                             end_datetime="2026-12-10T21:00:00")
    except Exception as e:
        print(key, "open failed:", e); continue
    print("==", key, name, dict(ds.sizes), list(ds.data_vars))
    for v in ds.data_vars:
        print("  ", v, ds[v].attrs.get("standard_name"), ds[v].attrs.get("units"))
    if "depth" in ds.dims:
        ds = ds.isel(depth=0)
    for lat, lon in PTS:
        p = ds.sel(latitude=lat, longitude=lon, method="nearest")
        for t in p["time"].values[::3]:
            q = p.sel(time=t)
            parts = []
            for a, b in zip(var[::2], var[1::2]):
                u, w = float(q[a]), float(q[b])
                parts.append("%s %.2fkn/%03.0f" % (a, np.hypot(u, w) * KN,
                                                   (np.degrees(np.arctan2(u, w)) + 360) % 360))
            print("  %.2f,%.2f %s  %s" % (lat, lon, str(t)[11:16], "  ".join(parts)))

# What the published world files hold: the builder's own steps.
import datetime as dt
from forecast_builder import cmems, grid
src = cmems.Source("cmems-glo", dt.datetime(2026, 12, 10, tzinfo=dt.timezone.utc))
for hour in (12, 18):
    f = src.fields(hour)
    g = src.grid
    for d in (1, 2):
        cu = grid.coarse(grid.fill_from_neighbours(f["current_u"], 1), d, step=g.step)
        cv = grid.coarse(grid.fill_from_neighbours(f["current_v"], 1), d, step=g.step)
        for lat in (49, 50):
            for lon in (-4, -3, -2):
                if lat % d or lon % d: continue
                r, c = int((lat + 90) / d), int((lon + 180) / d)
                u, v = cu[r, c], cv[r, c]
                print("world r%d %02dh %d,%d: %.2fkn/%03.0f" % (d, hour, lat, lon, np.hypot(u, v) * KN,
                      (np.degrees(np.arctan2(u, v)) + 360) % 360))
    r = int(round((49.40 - g.lat0) / g.step)); c = int(round((-2.79 - g.lon0) / g.step))
    print("full grid %02dh 49.40,-2.79: %.2fkn" % (hour, np.hypot(f["current_u"][r, c], f["current_v"][r, c]) * KN))

# The world files themselves, as the builder writes them, for the app's own reader.
import base64
from forecast_builder import build, models
for hour in (12, 18):
    f = src.fields(hour)
    f = {k: grid.fill_from_neighbours(v, 1) for k, v in f.items()}
    data = build.world_file(models.CMEMS_GLO, src.grid, f, 1, hour,
                            "2026-12-10T00:00:00Z", "2026-12-10T18:00:00Z")
    b = base64.b64encode(data).decode()
    print("WORLDFILE %d %d" % (hour, len(b)))
    for i in range(0, len(b), 4000):
        print("B64 %d %s" % (hour, b[i:i + 4000]))
