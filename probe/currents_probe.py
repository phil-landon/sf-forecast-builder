"""Temporary: print published currents at a few Channel points (diagnostic)."""
import gzip, sys, urllib.request
import numpy as np
from forecast_builder import sfwx

PTS = [(49.40, -2.79), (49.75, -2.30), (50.20, -1.50), (50.05, -3.50)]
KN = 1.943844

def get(url):
    try:
        raw = urllib.request.urlopen(url, timeout=60).read()
    except Exception as e:
        print("  ", url, "->", e); return None
    try: raw = gzip.decompress(raw)
    except OSError: pass
    return sfwx.unpack(raw)

def show(url, hours=range(12, 25)):
    got = get(url)
    if not got: return
    h, layers = got
    print("==", url, "run", h["run"], "hours", h["hours"][:3], "...", h["hours"][-1], "n", len(h["hours"]))
    for e in h["layers"]:
        if e["name"].startswith("current"): print("   layer", e["name"], e["scale"], e["units"], e["grid"])
    u, v = layers["current_u"], layers["current_v"]
    g = next(e["grid"] for e in h["layers"] if e["name"] == "current_u")
    for lat, lon in PTS:
        r = int(round((lat - g["lat0"]) / g["dlat"])); c = int(round((lon - g["lon0"]) / g["dlon"]))
        if not (0 <= r < g["rows"] and 0 <= c < g["cols"]): continue
        row = []
        for i, hr in enumerate(h["hours"]):
            if hr in hours:
                sp = np.hypot(u[i, r, c], v[i, r, c]) * KN
                d = (np.degrees(np.arctan2(u[i, r, c], v[i, r, c])) + 360) % 360
                row.append("%02dh %.2fkn/%03.0f" % (hr, sp, d) if np.isfinite(sp) else "%02dh nan" % hr)
        print("  %.2f,%.2f:" % (lat, lon), " ".join(row))

B = "https://sf-%s.pages.dev"
for f in ("f012", "f018", "f024"):
    show(B % "cmems-glo-maps" + "/maps/world/r1/%s.sfwx.gz" % f, hours=range(0, 200))
show(B % "cmems-glo-maps" + "/maps/band/n45w005.h168.sfwx.gz")
show(B % "cmems-glo-maps" + "/maps/band/n50w005.h168.sfwx.gz")
for site in ("cmems-glo-maps", "cmems-nws-maps", "cmems-ibi-maps"):
    for sq in ("n49w003", "n49w002", "n50w002"):
        show(B % site + "/coast/%s.sfwx.gz" % sq)
