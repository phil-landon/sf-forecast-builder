"""One-off: a regional Copernicus Marine wave model and ECMWF's 0.1 degree
waves against wave buoys, over the last two weeks. Results are printed as
notices. Regional values for past times are the model's own best estimate
(its analysis), so ECMWF is read twice: its own best estimate (hour 0),
which is the fair comparison, and 6 hours ahead."""

import datetime as dt
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

import copernicusmarine as cm
from forecast_builder import ecmwf, grid

AREAS = {
    "nws": ("NWSHELF_ANALYSISFORECAST_WAV_004_014", "INSITU_NWS_PHYBGCWAV_DISCRETE_MYNRT_013_036", (46, 62.7, -16, 13)),
    "bal": ("BALTICSEA_ANALYSISFORECAST_WAV_003_010", "INSITU_BAL_PHYBGCWAV_DISCRETE_MYNRT_013_032", (53.1, 65.9, 9.1, 30.2)),
    "ibi": ("IBI_ANALYSISFORECAST_WAV_005_005", "INSITU_IBI_PHYBGCWAV_DISCRETE_MYNRT_013_033", (26.2, 46, -18.8, 4.8)),
    "med": ("MEDSEA_ANALYSISFORECAST_WAV_006_017", "INSITU_MED_PHYBGCWAV_DISCRETE_MYNRT_013_035", (30.3, 45.9, -5.5, 36.2)),
}


def say(title, lines):
    print("::notice title=%s::%s" % (title, "%0A".join(str(x).replace("\n", "%0A") for x in lines)))


def datasets(product):
    r = cm.describe(product_id=product, disable_progress_bar=True)
    return [(d.dataset_id, [p.name for v in d.versions[:1] for p in v.parts]) for p in r.products for d in p.datasets]


def main(area):
    product, insitu, (s, n, w, e) = AREAS[area]
    models, obs = datasets(product), datasets(insitu)
    say(area + " datasets", models + obs)
    name = next(d for d, _ in models if "PT1H" in d)
    end = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None) - dt.timedelta(hours=18)
    end = end.replace(hour=end.hour // 6 * 6)
    if area == "bal":  # its buoy file stops at the end of November
        end = min(end, dt.datetime(2026, 11, 30, 0))
    times = [end - dt.timedelta(hours=6 * k) for k in range(56)][::-1]
    ds = cm.open_dataset(dataset_id=name, variables=["VHM0", "VTPK", "VMDR"], minimum_latitude=s, maximum_latitude=n,
                         minimum_longitude=w, maximum_longitude=e, service="arco-time-series")
    lat, lon = ds["latitude"].values, ds["longitude"].values
    say(area + " model", [name, "%d x %d, %.4f by %.4f degrees" % (len(lat), len(lon), lat[1] - lat[0], lon[1] - lon[0]),
                          "last time %s" % ds["time"].values[-1], "%.2f to %.2f N, %.2f to %.2f E" % (lat[0], lat[-1], lon[0], lon[-1])])
    did, parts = next((d, p) for d, p in obs if "irr" in d or "obs-ins" in d)
    part = next((p for p in parts if p == "latest"), None) or next(p for p in parts if "month" in p)
    df = cm.read_dataframe(dataset_id=did, dataset_part=part, variables=["VHM0"], minimum_latitude=s, maximum_latitude=n,
                           minimum_longitude=w, maximum_longitude=e, start_datetime=times[0] - dt.timedelta(hours=1),
                           end_datetime=times[-1] + dt.timedelta(hours=1), disable_progress_bar=True).reset_index()
    say(area + " buoys raw", [list(df.columns), len(df), df.head(3).to_string()])
    qc = next((c for c in df.columns if c.lower() in ("value_qc", "qc")), None)
    if qc:
        df = df[df[qc].isin([1, 2])]
    val = "value" if "value" in df.columns else "VHM0"
    df = df[df[val] < 25]  # some buoys send impossible heights
    pid = next(c for c in df.columns if "platform_id" in c or c == "platform")
    if "platform_type" in df.columns:
        df = df[df["platform_type"] == "MO"]  # moored buoys only
    df = df.copy()
    df["t"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None)
    df["h"] = df["t"].dt.round("h")
    df = df[(df["h"].isin(times)) & ((df["t"] - df["h"]).abs() <= np.timedelta64(31, "m"))]
    df = df.sort_values("t").groupby([pid, "h"]).agg({val: "median", "latitude": "median", "longitude": "median"}).reset_index()
    ids = sorted(df[pid].unique())
    print(len(ids), "buoys", dt.datetime.now(), flush=True)
    la = np.array([df[df[pid] == i]["latitude"].median() for i in ids])
    lo = np.array([df[df[pid] == i]["longitude"].median() for i in ids])
    o = np.full((len(times), len(ids)), np.nan)
    for r in df.itertuples():
        o[times.index(r.h.to_pydatetime()), ids.index(getattr(r, pid))] = getattr(r, val)
    # The regional model: the nearest sea point within one square.
    ri, ci = np.abs(lat[:, None] - la).argmin(0), np.abs(lon[:, None] - lo).argmin(0)
    cube = ds["VHM0"].sel(time=slice(times[0], times[-1]))
    pick = [int(np.abs(cube["time"].values - np.datetime64(t, "ns")).argmin()) for t in times]

    def near(k):
        r, c = slice(max(ri[k] - 1, 0), ri[k] + 2), slice(max(ci[k] - 1, 0), ci[k] + 2)
        v = cube.isel(latitude=r, longitude=c).values[pick]
        mid = v[:, ri[k] - r.start, ci[k] - c.start]
        with np.errstate(all="ignore"):
            return np.where(np.isnan(mid), np.nanmean(v.reshape(len(times), -1), axis=1), mid)

    with ThreadPoolExecutor(8) as p:
        m = np.stack(list(p.map(near, range(len(ids)))), axis=1)

    print("regional read", dt.datetime.now(), flush=True)
    r_, c_ = (la + 90) / 0.1, (lo + 180) / 0.1
    r0, c0 = np.floor(r_).astype(int), np.floor(c_).astype(int)
    a, b = r_ - r0, c_ - c0

    def ec(t, ahead):
        run = (t - dt.timedelta(hours=ahead)).replace(tzinfo=dt.timezone.utc)
        try:
            stream, names = ecmwf.LAYERS["wave_height"][:2]
            f = ecmwf.Source(run, "0p1").field(stream, names, ahead)
        except Exception as x:  # noqa: BLE001
            print("ECMWF left out", t, ahead, x)
            return np.full(len(ids), np.nan)
        f = grid.fill_from_neighbours(f, 1)
        v = np.stack([f[r0, c0], f[r0, c0 + 1], f[r0 + 1, c0], f[r0 + 1, c0 + 1]])
        wt = np.stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b]) * ~np.isnan(v)
        with np.errstate(all="ignore"):
            return np.where(wt.sum(0) > 0, np.nansum(v * wt, 0) / wt.sum(0), np.nan)

    with ThreadPoolExecutor(4) as p:
        q = np.stack(list(p.map(lambda t: ec(t, 6), times)))
        z = np.stack(list(p.map(lambda t: ec(t, 0), times)))
    land = np.zeros(len(ids), bool)
    f = ecmwf.Source((times[-1] - dt.timedelta(hours=6)).replace(tzinfo=dt.timezone.utc), "0p1").fields(6)["wave_height"]
    for k in range(len(ids)):
        land[k] = np.isnan(f[r0[k] - 1:r0[k] + 3, c0[k] - 1:c0[k] + 3]).any()
    ok = ~(np.isnan(o) | np.isnan(m) | np.isnan(q) | np.isnan(z))
    out = ["buoys %d, with both %d, near the coast %d; regional misses %d, ECMWF misses %d" % (
        len(ids), ok.any(0).sum(), (ok.any(0) & land).sum(), (np.isnan(m).all(0)).sum(), (np.isnan(q).all(0)).sum())]
    for title, sel in (("all", ok), ("near the coast", ok & land), ("open sea", ok & ~land),
                       ("near the coast, over 1 m", ok & land & (o >= 1)), ("near the coast, under 0.5 m", ok & land & (o < 0.5))):
        if not sel.any():
            continue
        x = [sel.sum(), o[sel].mean()]
        for v in (z, q, m):
            d = v[sel] - o[sel]
            x += [np.abs(d).mean(), d.mean(), np.sqrt((d ** 2).mean()), np.corrcoef(v[sel], o[sel])[0, 1]]
        out.append("%-28s n=%d mean %.2f | ECMWF now err %.3f bias %+.3f rms %.3f corr %.3f | 6 h err %.3f bias %+.3f rms %.3f corr %.3f | regional err %.3f bias %+.3f rms %.3f corr %.3f"
                   % ((title,) + tuple(x)))
    each = []
    for k in np.where(ok.any(0) & land)[0]:
        g = ok[:, k]
        each.append((ids[k], la[k], lo[k], g.sum(), o[g, k].mean(), np.abs(z[g, k] - o[g, k]).mean(), np.abs(m[g, k] - o[g, k]).mean()))
    out.append("regional closer at %d of %d coastal buoys" % (sum(x[6] < x[5] for x in each), len(each)))
    say(area + " result", out)
    rows = ["%s %.2f %.2f n%d obs %.2f ecmwf %.2f regional %.2f" % x for x in each]
    for i in range(0, min(len(rows), 90), 45):
        say(area + " coastal buoys", rows[i:i + 45])


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception:
        say(sys.argv[1] + " failed", traceback.format_exc().splitlines()[-12:])
        raise
