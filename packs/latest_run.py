"""Print the newest complete run of a model, e.g. 2026-12-09T12.

Usage: python packs/latest_run.py gfs|ecmwf|ecmwf-coast|ecmwf-weather|icon-eu|arome
ECMWF's world files and band tiles ("ecmwf") are read from its 0.25
degree files, the coast squares ("ecmwf-coast") from the 0.1 degree ones,
which come out about 2 hours later; each picks its own newest run. A run
counts only when its last hour is out, so a build never catches a run
half published (and then skips it as "already online").
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

HOURS = {"gfs": 360, "icon-eu": 120, "arome": 48}


def latest(model):
    if model in ("ecmwf", "ecmwf-coast"):
        from forecast_builder import ecmwf, models
        spec = models.SPECS[model]
        return ecmwf.latest_run(spec.max_hours, resolution=models.ECMWF_RESOLUTION[model])
    if model == "ecmwf-weather":
        from forecast_builder import weather
        return weather.latest_run()
    import build_forecast_pack as bfp
    provider = bfp.PROVIDERS[model]()
    return provider.latest_run(provider.hours(HOURS[model])[-1])


if __name__ == "__main__":
    print(latest(sys.argv[1]).strftime("%Y-%m-%dT%H"))
