"""DWD ICON-EU (about 7 km): 10 m wind and gusts over Europe.

DWD publishes ICON-EU only on the model's own grid of triangles, so each
field is moved to a regular 0.0625 degree grid (29.5 to 70.5 N, 23.5 W to
62.5 E). The download and regridding code is shared with the regional
packs (packs/build_forecast_pack.py: IconEu and Regridder), which also
know DWD's server and the archive copy used when DWD has no run.
"""

import os
import sys

import numpy as np

from . import grid

_PACKS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "packs")
if _PACKS not in sys.path:
    sys.path.insert(0, _PACKS)

import build_forecast_pack as bfp  # noqa: E402

S0, N0, W0, E0 = bfp.IconEu.domain
STEP = bfp.IconEu.step
GRID = grid.Grid(S0, W0, STEP, int(round((N0 - S0) / STEP)) + 1, int(round((E0 - W0) / STEP)) + 1)


def latest_run(last_hour):
    return bfp.IconEu().latest_run(last_hour)


class Source:
    """Reads one hour's ICON-EU wind and gusts on GRID."""

    def __init__(self, run, provider=None):
        self.run = run
        self.grid = GRID
        if provider is None:
            provider = bfp.IconEu()
            # Use the first server (DWD, then the archive) that has this run.
            for base in provider.bases:
                try:
                    if bfp.exists(provider.url(run, "wind_u", 0, base)):
                        provider.base = base
                        break
                except OSError:  # server unreachable: try the next one
                    continue
        self.provider = provider

    def fields(self, hour):
        out = {}
        for layer, (vals, g) in self.provider.grids_for_hour(
                self.run, hour, (S0, N0, W0, E0)).items():
            if (g["rows"], g["cols"]) != (GRID.rows, GRID.cols) or \
                    abs(g["lat0"] - S0) > 1e-6 or abs(g["lon0"] - W0) > 1e-6:
                raise RuntimeError("ICON-EU %s is not on the expected grid" % layer)
            out[layer] = np.asarray(vals, dtype=np.float32)
        return out
