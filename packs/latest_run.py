"""Print the newest complete run of a model, e.g. 2026-12-09T12.

Usage: python packs/latest_run.py gfs|ecmwf|icon-eu|arome
For ECMWF the 0.1 degree files decide (they come out last).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

HOURS = {"gfs": 168, "icon-eu": 120, "arome": 48}


def latest(model):
    if model == "ecmwf":
        from forecast_builder import build, ecmwf
        return ecmwf.latest_run(build.forecast_hours()[-1])
    import build_forecast_pack as bfp
    provider = bfp.PROVIDERS[model]()
    return provider.latest_run(provider.hours(HOURS[model])[-1])


if __name__ == "__main__":
    print(latest(sys.argv[1]).strftime("%Y-%m-%dT%H"))
