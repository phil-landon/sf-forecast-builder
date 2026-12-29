"""What each model gives and which files are made from it.

Every model is cut the same way (see build.py); a Spec says which kinds
of file it gets and on what grid:

| Model | World files | Band tiles | Coast squares | Hours |
| --- | --- | --- | --- | --- |
| ECMWF (from its 0.25 degree files) | 1 and 2 degrees | 0.5 degrees | none | 360 |
| ECMWF coast (from its 0.1 degree files) | none | none | 0.1 degrees | 168 |
| ECMWF weather (from its 0.25 degree files and ensemble) | none | 0.25 degrees, land too | none | 120 |
| GFS | 1 and 2 degrees | 0.5 degrees | none | 360 |
| ICON-EU | none | none | 0.0625 degrees (about 7 km) | 120 |
| AROME | none | none | 0.025 degrees (about 2.5 km) | 48 |
| Copernicus global currents | 1 and 2 degrees | 0.5 degrees | 1/12 degree | 240 |
| Copernicus North-West Shelf | none | none | 0.02 degrees | 168 |
| Copernicus Iberia-Biscay-Ireland | none | none | 0.025 degrees | 240 |
| Copernicus Mediterranean | none | none | 0.04 degrees | 120 |
| Copernicus waves: North-West Shelf, Baltic | none | none | 0.02 degrees | 168 |
| Copernicus waves: Mediterranean | none | none | 0.04 degrees | 168 |

Times are the same for every model: every 3 hours to 48 hours, then
every 6 hours. ECMWF and GFS go to 15 days (360 hours) in their world
files and band tiles. ECMWF's are made twice from each run: the world
files and band tiles from its 0.25 degree files, which come out about 2
hours sooner, and the coast squares ("ecmwf-coast", their own site) from
its 0.1 degree files. ECMWF's coast squares stop at 7 days (168 hours),
because a 9 km grid adds nothing that far ahead and a second, longer
version of 10,814 squares would not fit a site's file limit. AROME's coast squares come in a second version with every
hour as well (".s1"), because hour-by-hour changes such as sea breezes
are what it is good at. The Copernicus currents (cmems.py) have every
hour in their band tiles and coast squares, for the whole week, because
the tide turns within hours on every day.

Coast squares are 1 x 1 degree squares with sea and land within one
square of them. ECMWF picks them with its own land-sea mask; ICON-EU and
AROME use the same list (coast_squares.txt, made from ECMWF's mask), cut
to their area, so every model's squares have the same names.
"""

import os

from . import cmems, ecmwf, grid, weather
from .rain import previous_hour, rain_rate  # noqa: F401  (used by the model sources)

GFS_CREDITS = [
    "Wind, rain and wave forecasts: NOAA National Weather Service, GFS and "
    "GFS-Wave models (via NOAA Open Data Dissemination on AWS). NOAA does "
    "not endorse this product.",
]
ICON_CREDITS = [
    "Fine-scale wind forecasts: Deutscher Wetterdienst (DWD), ICON-EU "
    "model, licensed under CC BY 4.0. The data has been moved to a "
    "regular grid, cut to small areas and rounded.",
]
AROME_CREDITS = [
    "Fine-scale wind forecasts: Meteo-France, AROME model (data from "
    "meteo.data.gouv.fr, Licence Ouverte / Open Licence 2.0). The data "
    "has been cut to small areas and rounded.",
]

WAVES = {"wave_height": ("m", 0.1), "wave_period": ("s", 0.5), "wave_from": ("deg", 5.0)}
WIND = {"wind_u": ("m/s", 0.1), "wind_v": ("m/s", 0.1), "gust": ("m/s", 0.2)}
RAIN = {"rain": ("mm/h", 0.1)}
CURRENTS = {"current_u": ("m/s", 0.05), "current_v": ("m/s", 0.05)}


def forecast_hours(max_hours=168):
    """3-hourly to 48 hours, then 6-hourly."""
    return [h for h in range(0, max_hours + 1, 3) if h <= 48 or h % 6 == 0]


class Spec:
    """One model's files. [coast] is None (no coast squares), "mask" (pick
    them with the model's land-sea mask) or "list" (coast_squares.txt, cut
    to the model's grid)."""

    def __init__(self, key, model, provider, layers, credits, notes, max_hours,
                 world=False, band_stride=None, coast=None, hourly=False,
                 index_names=("index.json",), every_hour=False, coast_max_hours=None,
                 providers=None, every_three=False, band_land=False, band_versions=None):
        self.key, self.model, self.provider = key, model, provider
        self.layers, self.credits, self.notes = layers, credits, notes
        self.max_hours, self.world, self.band_stride = max_hours, world, band_stride
        self.coast, self.hourly, self.index_names = coast, hourly, index_names
        # Every hour in every band tile and coast square (one version),
        # instead of the common times plus an hourly ".s1" version.
        self.every_hour = every_hour
        # Every 3 hours all the way, instead of 6-hourly after 48.
        self.every_three = every_three
        # Band tiles of land as well as sea.
        self.band_land = band_land
        # The lengths of band tile to make (None: the usual ones).
        self.band_versions = band_versions
        # Coast squares stop here when they stop before the rest.
        self.coast_max_hours = coast_max_hours or max_hours
        # Each kind of file names its own provider, so a reader can tell
        # them apart (and rank their grids) from the file alone.
        self.providers = {}
        if world:
            self.providers["world"] = key + "-map"
        if band_stride:
            self.providers["band"] = key + "-band"
        if coast:
            self.providers["coast"] = key + "-coast"
        self.providers.update(providers or {})

    def hours(self, max_hours=None):
        """Every forecast hour to fetch."""
        m = min(max_hours or self.max_hours, self.max_hours)
        if self.hourly or self.every_hour:
            return list(range(0, m + 1))
        if self.every_three:
            return list(range(0, m + 1, 3))
        return forecast_hours(m)

    def common(self, hours):
        """The hours every model's files have (3-hourly, then 6-hourly);
        all of them for models with [every_hour] or [every_three]."""
        if self.every_hour or self.every_three:
            return list(hours)
        keep = set(forecast_hours(self.max_hours))
        return [h for h in hours if h in keep]


ECMWF_LAYERS = {layer: (units, scale) for layer, (_, _, units, scale) in ecmwf.LAYERS.items()}
ECMWF_NOTES = {
    "world": "ECMWF IFS averaged to %d degree(s), every 6 hours. For an "
             "overview only: coasts, headlands and small features are not in it.",
    "band": "ECMWF IFS at 0.5 degrees (about 55 km), every 3 hours for 2 days, "
            "then every 6 hours to 15 days. Coastal detail is in the coast squares.",
    "coast": "ECMWF IFS at 0.1 degrees (about 9 km), to 7 days. Points that straddle the "
             "coast mix land and sea, so wind right at the shore can read light; "
             "waves on such points are taken from the open sea next to them.",
}

# World files and band tiles, from the 0.25 degree files (2 hours sooner
# than the 0.1 degree ones, and thinned to 0.5 degrees either way).
ECMWF = Spec(
    "ecmwf", "ECMWF", "ecmwf-0p25", ECMWF_LAYERS, ecmwf.CREDITS, ECMWF_NOTES,
    360, world=True, band_stride=2,
    index_names=("index.json", "ecmwf-0p1.json"),
)

# Coast squares, from the 0.1 degree files, on a site of their own.
ECMWF_COAST = Spec(
    "ecmwf-coast", "ECMWF", "ecmwf-0p1", ECMWF_LAYERS, ecmwf.CREDITS, ECMWF_NOTES,
    168, coast="mask", providers={"coast": "ecmwf-coast"},
)

# The everyday weather (weather.py), on a site of its own: one length of
# band tile, at the full 0.25 degrees, for land as well as sea.
ECMWF_WEATHER = Spec(
    "ecmwf-weather", "ECMWF", "ecmwf-weather", weather.LAYERS, weather.CREDITS,
    {"band": "ECMWF IFS at 0.25 degrees (about 28 km), every 3 hours for 5 days. The "
             "chance of rain is the share of ECMWF's 50 ensemble forecasts with at least "
             "%g mm. Hills, valleys and sea breezes are smoothed out." % weather.WET_MM},
    weather.MAX_HOURS, band_stride=1, every_three=True, band_land=True,
    band_versions=(weather.MAX_HOURS,),
)

# Which of ECMWF's files each ECMWF spec reads.
ECMWF_RESOLUTION = {"ecmwf": "0p25", "ecmwf-coast": "0p1"}

GFS = Spec(
    "gfs", "GFS", "gfs",
    dict(WIND, **RAIN, **WAVES), GFS_CREDITS,
    {
        "world": "GFS averaged to %d degree(s), every 6 hours. For an overview "
                 "only: coasts, headlands and small features are not in it.",
        "band": "GFS at 0.5 degrees (about 55 km), every 3 hours for 2 days, then "
                "every 6 hours to 15 days. A second opinion beside ECMWF, and the backup "
                "when ECMWF is late. Gusts are the gust at that moment; rain "
                "is the average since the previous time.",
    },
    360, world=True, band_stride=2,
)

ICON_EU = Spec(
    "icon", "ICON-EU", "icon-eu", WIND, ICON_CREDITS,
    {"coast": "DWD ICON-EU at 0.0625 degrees (about 7 km), every 3 hours for 2 "
              "days, then every 6 hours to 5 days. Wind and gusts only: waves "
              "come from ECMWF or GFS."},
    120, coast="list",
)

AROME = Spec(
    "arome", "AROME", "arome", WIND, AROME_CREDITS,
    {"coast": "Meteo-France AROME at 0.025 degrees (about 2.5 km), about 2 days "
              "ahead. Wind and gusts only: waves come from ECMWF or GFS."},
    48, coast="list", hourly=True,
)

CURRENT_NOTE = "Currents: ocean circulation plus tide (no wave drift), every hour."


def _currents(key, notes, **kw):
    r = cmems.REGIONS[key]
    return Spec(key, "Copernicus Marine " + r.name, key, dict(CURRENTS), r.credits,
                notes, r.hours, coast="list", every_hour=True, **kw)


CMEMS_GLO = _currents("cmems-glo", {
    "world": "Copernicus Marine global ocean forecast averaged to %d degree(s), every "
             "6 hours. For an overview only.",
    "band": "Copernicus Marine global ocean forecast at 0.5 degrees, every hour. "
            "Ocean circulation plus tide.",
    "coast": "Copernicus Marine global ocean forecast at 1/12 degree (about 9 km). "
             + CURRENT_NOTE,
}, world=True, band_stride=6)
CMEMS_NWS = _currents("cmems-nws", {
    "coast": "Copernicus Marine North-West Shelf forecast (about 1.5 km) at 0.02 "
             "degrees. " + CURRENT_NOTE})
CMEMS_IBI = _currents("cmems-ibi", {
    "coast": "Copernicus Marine Iberia-Biscay-Ireland forecast (about 2.5 km) at 0.025 "
             "degrees. " + CURRENT_NOTE})
CMEMS_MED = _currents("cmems-med", {
    "coast": "Copernicus Marine Mediterranean forecast (about 4 km) at 0.04 degrees. "
             + CURRENT_NOTE})

WAVE_NOTE = ("Waves only: height, peak period and the direction they come from, every 3 hours "
             "for 2 days, then every 6 hours to 7 days.")


def _waves(key, notes):
    r = cmems.REGIONS[key]
    return Spec(key, "Copernicus Marine " + r.name, key, dict(WAVES), r.credits,
                {"coast": notes + " " + WAVE_NOTE}, r.hours, coast="list")


WAVES_NWS = _waves("waves-nws", "Copernicus Marine North-West Shelf wave forecast (about "
                   "1.5 km) at 0.02 degrees.")
WAVES_BAL = _waves("waves-bal", "Copernicus Marine Baltic wave forecast (about 2 km) at 0.02 "
                   "degrees.")
WAVES_MED = _waves("waves-med", "Copernicus Marine Mediterranean wave forecast (about 4 km) at "
                   "0.04 degrees.")

SPECS = {s.key: s for s in (ECMWF, ECMWF_COAST, ECMWF_WEATHER, GFS, ICON_EU, AROME,
                            CMEMS_GLO, CMEMS_NWS, CMEMS_IBI, CMEMS_MED,
                            WAVES_NWS, WAVES_BAL, WAVES_MED)}

COAST_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "coast_squares.txt")


def listed_coast_squares(g, path=COAST_LIST):
    """(name, south, west) of each listed coast square wholly inside [g]."""
    with open(path) as f:
        names = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    for name in names:
        south, west = grid.parse_square(name)
        if g.covers(south, west, 1):
            yield name, south, west
