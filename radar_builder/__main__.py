"""Builds every region's radar files:  python -m radar_builder OUT_DIR

Writes OUT_DIR/radar/index.json and, for each region, wide.sfradar.gz and its
5 degree tiles (docs/RADAR.md). A region whose pictures are missing or old is
left out, with a warning, so a map falls back on the forecast there.
"""

import datetime as dt
import json
import os
import sys

from .files import cut, overview, pack
from .move import carried, motion
from .sources import REGIONS, UTC

STEP = 15  # minutes between the times in a file
BACK = 4  # pictures before the newest
AHEAD = 9  # times after it: two hours, and what has gone by when it is read
OLDEST = dt.timedelta(minutes=45)  # a newest picture older than this is no use


def chosen(times):
    """The newest time and, for each step back, the picture nearest it, within
    5 minutes: {minutes: time}."""
    newest = max(times)
    out = {0: newest}
    for k in range(1, BACK + 1):
        want = newest - dt.timedelta(minutes=k * STEP)
        near = min(times, key=lambda t: abs(t - want))
        if abs(near - want) <= dt.timedelta(minutes=5):
            out[-k * STEP] = near
    return out


def frames_of(region, now):
    """(newest time, minutes, frames), or an error that says what is missing."""
    known = region.pictures(now)
    if not known:
        raise ValueError("no pictures in the last two hours")
    use = chosen(list(known))
    if now - use[0] > OLDEST:
        raise ValueError("the newest picture is from %s" % use[0].isoformat())
    if -STEP not in use:
        raise ValueError("no picture from a quarter of an hour before the newest")
    seen = {}
    for m in sorted(use):
        try:
            seen[m] = region.picture(known[use[m]])
        except (OSError, ValueError) as e:
            if m >= -STEP:
                raise
            print("::warning::%s: the picture at %s is left out: %s" % (region.key, use[m], e))
    apart = (use[0] - use[-STEP]).total_seconds() / 60
    flow = motion(seen[-STEP], seen[0]) * (STEP / apart)
    ahead = list(carried(seen[0], flow, AHEAD))
    minutes = sorted(seen) + [k * STEP for k in range(1, AHEAD + 1)]
    return use[0], minutes, [seen[m] for m in sorted(seen)] + ahead


def build(region, now, out):
    """Writes [region]'s files and returns its part of the index."""
    time, minutes, frames = frames_of(region, now)
    folder = os.path.join(out, region.key)
    os.makedirs(folder, exist_ok=True)
    g, sizes = region.grid, {}

    def write(name, south, west, step, cube):
        data = pack(region, time, minutes, south, west, step, cube)
        with open(os.path.join(folder, name + ".sfradar.gz"), "wb") as f:
            f.write(data)
        sizes[name] = len(data)

    for name, south, west, cube in cut(region, frames):
        write(name, south, west, g.step, cube)
    tiles = sorted(sizes)
    write("wide", g.south, g.west, round(g.step * region.wide, 6), overview(region, frames))
    print("%s: picture of %s, %d min old, %d tiles, %.0f KB in all, largest %.0f KB, overview %.0f KB" % (
        region.key, time.isoformat(), (now - time).total_seconds() / 60, len(tiles),
        sum(sizes.values()) / 1024, max(sizes[t] for t in tiles) / 1024, sizes["wide"] / 1024))
    return {"key": region.key, "time": time.strftime("%Y-%m-%dT%H:%M:00Z"),
            "south": g.south, "west": g.west, "north": round(g.south + g.rows * g.step, 6),
            "east": round(g.west + g.cols * g.step, 6), "tiles": tiles,
            "credit": region.credit, "licence": region.licence}


def main(args):
    if len(args) != 1:
        sys.exit(__doc__)
    out = os.path.join(args[0], "radar")
    os.makedirs(out, exist_ok=True)
    built = []
    for region in REGIONS:
        try:
            built.append(build(region, dt.datetime.now(UTC), out))
        except Exception as e:  # one office's trouble never stops the others
            print("::warning::%s left out: %s" % (region.key, e))
    if not built:
        sys.exit("No radar at all")
    with open(os.path.join(out, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"format": 1, "regions": built}, f, separators=(",", ":"))


if __name__ == "__main__":
    main(sys.argv[1:])
