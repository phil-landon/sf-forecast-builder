"""python -m surge_builder OUT_DIR            the newest run
python -m surge_builder OUT_DIR --online URL  nothing if URL (the published
                                              index.json) already has that run
python -m surge_builder OUT_DIR --quick       two hours only, to check it works

Writes surge.sfsurge.gz and index.json. Prints built=true or built=false for the
workflow."""

import argparse
import datetime as dt
import json
import os
import urllib.request

from . import build, noaa


def online_run(url: str) -> str:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=noaa.AGENT), timeout=30) as r:
            return json.load(r).get("run", "")
    except (OSError, ValueError):
        return ""


def main():
    p = argparse.ArgumentParser(prog="surge_builder", description=__doc__)
    p.add_argument("out")
    p.add_argument("--online", default="")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    run = noaa.newest_run(dt.datetime.now(dt.timezone.utc))
    name = run.strftime("%Y-%m-%dT%H:%M:%SZ")
    if a.online and online_run(a.online) == name:
        print("run %s is already online\nbuilt=false" % name)
        return
    data = build.build(noaa.Stofs(run), last=build.STEP_HOURS if a.quick else None)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "surge.sfsurge.gz"), "wb") as f:
        f.write(data)
    with open(os.path.join(a.out, "index.json"), "w") as f:
        json.dump({"run": name, "bytes": len(data), "credit": noaa.CREDIT}, f)
    print("run %s, %d KB\nbuilt=true" % (name, len(data) // 1000))


if __name__ == "__main__":
    main()
