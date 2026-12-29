"""Command line: python -m forecast_builder OUT_DIR [--model M] [options]."""

import argparse
import datetime as dt
import json
import os
import sys

from . import build, ecmwf, models, seal


def online_run(site, index_name="index.json"):
    """The run the published site already has, or None."""
    try:
        raw = ecmwf.fetch(site.rstrip("/") + "/" + index_name, tries=2)
        return json.loads(raw).get("run") if raw else None
    except Exception:
        return None


def source_for(key, run):
    if key.startswith(("cmems-", "waves-")):
        from . import cmems
        return cmems.Source(key, run)
    if key in models.ECMWF_RESOLUTION:
        return ecmwf.Source(run, models.ECMWF_RESOLUTION[key])
    if key == "ecmwf-weather":
        from . import weather
        return weather.Source(run)
    if key == "gfs":
        from . import gfs
        return gfs.Source(run)
    if key == "icon":
        from . import icon
        return icon.Source(run)
    from . import arome
    return arome.Source(run)


def latest_run(key, last_hour):
    if key.startswith(("cmems-", "waves-")):
        from . import cmems
        return cmems.latest_run(last_hour, key=key)
    if key in models.ECMWF_RESOLUTION:
        return ecmwf.latest_run(last_hour, resolution=models.ECMWF_RESOLUTION[key])
    if key == "ecmwf-weather":
        from . import weather
        return weather.latest_run(last_hour)
    if key == "gfs":
        from . import gfs
        return gfs.latest_run(last_hour)
    if key == "icon":
        from . import icon
        return icon.latest_run(last_hour)
    from . import arome
    return arome.latest_run(last_hour)


def main(argv=None):
    p = argparse.ArgumentParser(description=build.__doc__.split("\n")[0])
    p.add_argument("out", help="output folder (gets main/ and coast/)")
    p.add_argument("--model", default="ecmwf", choices=sorted(models.SPECS),
                   help="which model (default ecmwf)")
    p.add_argument("--run", help="model run, e.g. 2026-12-09T12 (default: newest complete)")
    p.add_argument("--hours", type=int, help="how far ahead (default: all the model's hours)")
    p.add_argument("--band", help="only these band tiles, e.g. n45w010,n50w005 (for tests)")
    p.add_argument("--coast", help="only these coast squares, e.g. n48w006 (for tests)")
    p.add_argument("--coast-base", help="where the coast squares are published, written "
                   "into the index (a URL, or a path relative to the index)")
    p.add_argument("--no-world", action="store_true", help="skip the world files")
    p.add_argument("--keep-online", metavar="URL",
                   help="stop if the site at URL already has this run")
    p.add_argument("--workers", type=int, default=4, help="downloads at once (default 4)")
    a = p.parse_args(argv)
    spec = models.SPECS[a.model]
    hours = spec.hours(a.hours)
    if a.run:
        run = dt.datetime.strptime(a.run, "%Y-%m-%dT%H").replace(tzinfo=dt.timezone.utc)
    else:
        run = latest_run(a.model, hours[-1])
    if a.model == "arome":
        from . import arome
        if arome.Source(run).layout() is None:
            # The 0.025 degree files can lag the 0.01 degree ones that
            # chose the run: use the newest run that has them.
            try:
                run = arome.latest_run(hours[-1], before=run)
                print("AROME: using run %s, the newest with 0.025 degree files" % run.isoformat())
            except RuntimeError as e:
                print("AROME:", e)
    run_iso = run.strftime("%Y-%m-%dT%H:%M:%SZ")
    built = True
    if a.keep_online and online_run(a.keep_online, spec.index_names[-1]) == run_iso:
        print("Run %s is already online: nothing to do" % run_iso)
        built = False
    else:
        print("Using %s run %s, %d forecast times" % (spec.model, run_iso, len(hours)))
        print(seal.describe(seal.env_key()))
        build.build(a.out, source_for(a.model, run), run, hours,
                    only_band=set(a.band.split(",")) if a.band else None,
                    only_coast=set(a.coast.split(",")) if a.coast else None,
                    world=not a.no_world, workers=a.workers, spec=spec,
                    coast_base=a.coast_base)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write("built=%s\n" % ("true" if built else "false"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
