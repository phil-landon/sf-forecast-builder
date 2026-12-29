"""python -m history_builder OUT_DIR --month 1      one month's files
python -m history_builder OUT_DIR --finish        the index, once all 12 are there
Add --fine for the finer winds or --waves for the waves, which each go in a
folder and a site of their own, and --quick for one year and one tile, to
check that the tools work."""

import argparse

from . import build, fine, waves
from .era5 import Era5


def main():
    p = argparse.ArgumentParser(prog="history_builder", description=__doc__)
    p.add_argument("out")
    p.add_argument("--month", type=int, choices=range(1, 13))
    p.add_argument("--finish", action="store_true")
    kind = p.add_mutually_exclusive_group()
    kind.add_argument("--fine", action="store_true")
    kind.add_argument("--waves", action="store_true")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if bool(a.month) == a.finish:
        p.error("give --month or --finish")
    make = fine if a.fine else waves if a.waves else build
    if a.finish:
        index = make.finish(a.out)
        print("index: %d tiles, years %d to %d" % (len(index["tiles"]), index["years"][0], index["years"][-1]))
        return
    source = Era5()
    years = build.whole_years(source.last_time())[-1:] if a.quick else None
    make.build_month(a.out, source, a.month, years, only_tiles=["n15w045"] if a.quick else None)


if __name__ == "__main__":
    main()
