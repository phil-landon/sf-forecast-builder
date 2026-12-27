"""Builds one source's traffic density files.

    python -m ais_builder OUT_DIR --source emodnet      # or leisure-emodnet
    python -m ais_builder OUT_DIR --source emodnet --quick
    python -m ais_builder OUT_DIR --source emodnet --input file.zip

Writes, ready to publish as one site:

    OUT_DIR/ais/index.json           what the site holds (written last)
    OUT_DIR/ais/world.sfais.gz       the whole world at 0.2 degrees
    OUT_DIR/ais/tiles/n50w005.sfais.gz   5 x 5 degree tiles at 0.01 degrees
    OUT_DIR/run.json                 when it was built, from which data

Every square is ranked against all the source's squares with traffic
(0-100), so ``--quick`` ranks against the Channel only. Leisure boats
are indexed by their hours instead (sfais.py).

``--quick`` builds only a box round the English Channel (a pull request
check that the downloads and reading still work).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

from forecast_builder import seal

from . import grid, sfais, sources

QUICK_BOX = (45.0, -10.0, 55.0, 5.0)  # south, west, north, east

# The app's levels on the 0-100 index (low 80, medium 92, high 98, the
# busiest 99 drawn purple; chosen after comparing real maps, app PR 109), and the hours each
# starts at, printed for each build.
LEVELS = {"low": 80, "medium": 92, "high": 98, "busiest": 99}


def build(src: sources.Source, out: Path, box=None, now: dt.datetime | None = None) -> dict:
    started = time.time()
    now = now or dt.datetime.now(dt.timezone.utc)
    bounds = src.bounds()
    limit = bounds
    if box:
        limit = (max(bounds[0], box[0]), max(bounds[1], box[1]),
                 min(bounds[2], box[2]), min(bounds[3], box[3]))
    by_hours = getattr(src, "by_hours", False)
    cutter = grid.Cutter(src.header, box=limit, step=src.step,
                         median=getattr(src, "median", False),
                         by_hours=by_hours)
    for north in grid.band_norths(limit):
        t = time.time()
        cutter.add_band(north, src.band(north))
        print(f"{src.key}: band {north - grid.TILE_DEG} to {north} read ({time.time() - t:.0f} s)")
    cutter.finish()

    hours_at = sfais.hours_at if by_hours else cutter.percentile

    site = out / "ais"
    (site / "tiles").mkdir(parents=True, exist_ok=True)
    sizes = []
    for name, data in sorted(cutter.tiles.items()):
        (site / "tiles" / f"{name}.sfais.gz").write_bytes(data)
        sizes.append(len(data))
    world = cutter.world_file()
    (site / "world.sfais.gz").write_bytes(world)

    index = {
        "format": 1,
        "source": src.key,
        "period": src.period,
        "built": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "units": (
            "index 0-100 (log scale of hours per km2 per month)" if by_hours
            else "index 0-100 (rank among the source's squares with traffic)"
        ),
        "hoursAtIndex": {str(q): round(hours_at(q), 4) for q in (10, 25, 50, 60, 75, 80, 90, 95, 99)},
        "step": src.step,
        "tileDegrees": grid.TILE_DEG,
        "bounds": [round(v, 3) for v in bounds],
        "world": {"file": "world.sfais.gz", "step": grid.WORLD_STEP, "bytes": len(world)},
        "tiles": sorted(cutter.tiles),
        "tileBytes": round(sum(sizes) / len(sizes)) if sizes else 0,
        "credits": src.header["credits"],
        "licence": src.header["licence"],
    }
    (site / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    run = {"source": src.key, "period": src.period, "built": index["built"]}
    (out / "run.json").write_text(json.dumps(run))

    seconds = time.time() - started
    print(
        f"{src.key}: {len(sizes)} tiles, {sum(sizes) / 1e6:.1f} MB, "
        f"average {index['tileBytes'] / 1e3:.0f} KB, world {len(world) / 1e3:.0f} KB, "
        f"busiest {cutter.busiest:.0f} h/km2/month, {seconds:.0f} s"
    )
    print("  squares with traffic, hours at percentiles: " + ", ".join(
        f"p{q} {cutter.percentile(q):.3g}" for q in (10, 25, 50, 75, 90, 95, 99)
    ))
    for name, at in ({} if by_hours else LEVELS).items():
        print(f"  {name} (index {at} and up) starts at {cutter.percentile(at):.3g} h/km2/month")
    return index


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="ais_builder", description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--source", choices=sorted(sources.OPENERS), required=True)
    p.add_argument("--input", type=Path, help="a zip already downloaded")
    p.add_argument("--work", type=Path, default=Path("work"), help="where downloads go")
    p.add_argument("--quick", action="store_true", help="only the English Channel")
    a = p.parse_args(argv)
    src = sources.OPENERS[a.source](a.work, a.input)
    print(seal.describe(seal.env_key()))
    build(src, a.out, box=QUICK_BOX if a.quick else None)
