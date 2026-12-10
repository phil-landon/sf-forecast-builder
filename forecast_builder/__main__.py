"""Command line: python -m forecast_builder OUT_DIR [options]."""

import argparse
import datetime as dt
import json
import os
import sys

from . import build, ecmwf


def online_run(site):
    """The run the published site already has, or None."""
    try:
        raw = ecmwf.fetch(site.rstrip("/") + "/ecmwf-0p1.json", tries=2)
        return json.loads(raw).get("run") if raw else None
    except Exception:
        return None


def main(argv=None):
    p = argparse.ArgumentParser(description=build.__doc__.split("\n")[0])
    p.add_argument("out", help="output folder (gets main/ and coast/)")
    p.add_argument("--run", help="ECMWF run, e.g. 2026-12-09T12 (default: newest complete)")
    p.add_argument("--hours", type=int, default=168, help="how far ahead (default 168)")
    p.add_argument("--band", help="only these band tiles, e.g. n45w010,n50w005 (for tests)")
    p.add_argument("--coast", help="only these coast squares, e.g. n48w006 (for tests)")
    p.add_argument("--no-world", action="store_true", help="skip the world files")
    p.add_argument("--keep-online", metavar="URL",
                   help="stop if the site at URL already has this run")
    p.add_argument("--workers", type=int, default=4, help="downloads at once (default 4)")
    a = p.parse_args(argv)
    hours = build.forecast_hours(a.hours)
    if a.run:
        run = dt.datetime.strptime(a.run, "%Y-%m-%dT%H").replace(tzinfo=dt.timezone.utc)
    else:
        run = ecmwf.latest_run(hours[-1])
    run_iso = run.strftime("%Y-%m-%dT%H:%M:%SZ")
    built = True
    if a.keep_online and online_run(a.keep_online) == run_iso:
        print("Run %s is already online: nothing to do" % run_iso)
        built = False
    else:
        print("Using ECMWF 0.1 degree run %s, %d forecast times" % (run_iso, len(hours)))
        build.build(a.out, build.Source(run), run, hours,
                    only_band=set(a.band.split(",")) if a.band else None,
                    only_coast=set(a.coast.split(",")) if a.coast else None,
                    world=not a.no_world, workers=a.workers)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write("built=%s\n" % ("true" if built else "false"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
