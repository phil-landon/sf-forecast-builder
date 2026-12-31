# Forecast builder

Cuts free open-data wind, rain, wave and ocean current forecasts from
weather and ocean models into
small static files that a map app can download and use offline. Every
model is cut the same way, into up to three kinds of file:

| Files | What | Times |
| --- | --- | --- |
| **World** (`main/world/r1/f006.sfwx.gz`, `r2/`) | whole world, one file per time, 1 and 2 degrees (means of the model's squares); wind, rain, waves and currents only | every 6 h |
| **Band tiles** (`main/band/n50w005.h168.sfwx.gz`; versions `.h48`, `.h120`, `.h168`, `.h240`, `.h360`, each up to that hour) | 5 x 5 degree tiles with sea, 0.5 degrees, for the area round a route | every 3 h to 48 h, then every 6 h |
| **Coast squares** (`coast/coast/n50w002.sfwx.gz`) | 1 x 1 degree squares with sea and land within one square, at the model's full grid | as the band tiles, to 7 days at most |

Which model gets what (`forecast_builder/models.py`), with sizes measured
on real runs (9 and 10 December 2026):

| Model | World | Band tiles | Coast squares | Ahead | Run time |
| --- | --- | --- | --- | --- | --- |
| ECMWF IFS (`--model ecmwf`, from its 0.25 degree files) | about 130 / 40 KB a time (with rain) | 2,186 tiles, 17 KB (`h168`), 8 KB (`h48`) | none | 15 days, four runs a day | about 2 min for 7 days; longer for 15 |
| ECMWF IFS coast (`--model ecmwf-coast`, from its 0.1 degree files) | none | none | 10,814 at 0.1 degrees (about 9 km), 13 KB, to 7 days | 7 days, four runs a day | about 2 min |
| ECMWF everyday weather (`ecmwf-weather`, from its 0.25 degree files and ensemble) | none | all 2,592 tiles, land too, at 0.25 degrees (about 28 km), every 3 hours, 44 KB (`h120`) | none | 5 days, four runs a day | about 1.5 min |
| NOAA GFS (`gfs`) | 108 / 34 KB a time (with rain) | 2,161 tiles, 16 KB / 8 KB | none | 15 days | under 1 min for 7 days; longer for 15 |
| DWD ICON-EU (`icon`) | none | none | 1,228 at 0.0625 degrees (about 7 km), 16 KB; wind and gusts only | 5 days | under 1 min |
| Copernicus Marine global currents (`cmems-glo`) | 1 and 2 degrees | 0.5 degrees | 1/12 degree (about 9 km); every hour, band tiles too | 10 days | about 15 min |
| Copernicus Marine North-West Shelf (`cmems-nws`) | none | none | 0.02 degrees (from about 1.5 km), every hour | 7 days | about 3 min |
| Copernicus Marine Iberia-Biscay-Ireland (`cmems-ibi`) | none | none | 0.025 degrees (from about 2.5 km), every hour | 10 days | about 5 min |
| Copernicus Marine Mediterranean (`cmems-med`) | none | none | 0.04 degrees (from about 4 km), every hour | about 5 days | about 3 min |
| Copernicus Marine North-West Shelf waves (`waves-nws`) | none | none | 0.02 degrees (from about 1.5 km) | 7 days | about 1 min |
| Copernicus Marine Baltic waves (`waves-bal`) | none | none | 0.02 degrees (from about 2 km) | 7 days | about 1.5 min |
| Copernicus Marine Mediterranean waves (`waves-med`) | none | none | 0.04 degrees (from about 4 km) | 7 days | about 1.5 min |
| Meteo-France AROME (`arome`) | none | none | 243 squares in 37.5 to 55.4 N, 12 W to 16 E at 0.025 degrees (about 2.5 km), 56 KB; wind and gusts only; plus an hourly version `<square>.s1.sfwx.gz`, 158 KB | 2 days | about 2.5 min |

ECMWF and GFS go to 15 days (360 hours) in their world files and band
tiles. ECMWF runs four times a day: the 00 and 12 UTC runs go to 15 days,
the 06 and 18 UTC runs to 6 days (144 hours), so a 06 or 18 UTC build
takes its hours after 144 from the run 6 hours before; its index says so
(`"tail": {"run": ..., "fromHour": 150}`), and so do the notes of the
files that hold those hours. Band tiles come in one version per length (2, 5, 7, 10 and 15
days, up to the model's own end), so a phone downloads only as far ahead
as it wants. ECMWF's coast squares stop at 7 days: a 9 km grid adds
nothing that far ahead, and a second version of 10,814 squares would not
fit a 20,000-file site.

The coast squares of ICON-EU and AROME are the ECMWF list
(`forecast_builder/coast_squares.txt`, from ECMWF's land-sea mask) cut to
each model's area, so every model's squares have the same names.

Each run also writes, in `main/`, `index.json` (the run, times, which
files exist, average sizes, credits, and `coastBase`, where the coast
squares are published) and, for models with coast squares, `coast.json`
(their names). ECMWF's main index is also written as `ecmwf-0p1.json`
(an older name, kept for older readers). The
index is written last, so a reader never sees a new index before its
files. Names give the south-west corner: `n50w005` is 50 N, 5 W. `main/`
and `coast/` are separate folders so each can go on a static host with a
file-count limit (for example Cloudflare Pages, 20,000 files).

The file format is described in [docs/FORMAT.md](docs/FORMAT.md).

## Ice on the Baltic

`python -m ice_builder OUT_DIR` writes `ice.json`, the outline of the ice on
the Baltic (at least a tenth of the sea covered) from the newest ice chart of
the Finnish Meteorological Institute, as Copernicus Marine gives it out. The
Ice workflow publishes it each day on its own site, `<prefix>-ice-maps`. A few
KB; `ice_builder/__main__.py` says what is in it. In December 2026 the first
real chart gave 12 areas.

## Rain radar

`python -m radar_builder OUT_DIR` writes where it is raining, seen by weather
radar in the UK and the US, and where that rain should be over the next two
hours. The Rain radar workflow publishes it about every quarter of an hour on
its own site, `<prefix>-rain-radar`. [docs/RADAR.md](docs/RADAR.md) has the
files, the licences and how well it does.

## Running it

```
pip install -r requirements.txt
python -m forecast_builder OUT_DIR                 # ECMWF, newest complete run, 15 days
python -m forecast_builder OUT_DIR --model gfs     # or icon, arome
python -m forecast_builder OUT_DIR --run 2026-12-09T12 --hours 48
python -m forecast_builder OUT_DIR --hours 6 --band n50w005 --coast n50w002   # quick try
```

ECMWF publishes a whole run at once: the 0.25 degree files about 7.5
hours after the run's time and the 0.1 degree files about 2 hours later
(measured on the Google and Amazon copies, December 2026; both copies get
them at the same minute). So the world files and band tiles, which are
averaged or thinned to 0.5 degrees and coarser anyway, are built from the
0.25 degree files as soon as they are out, and the coast squares
(`ecmwf-coast`, their own site with their own `maps/index.json` and
`maps/coast.json`) from the 0.1 degree files when those are. The 06 and
18 UTC runs go to 144 hours on both grids (ECMWF's pages still said 90 in
December 2026). The workflow wakes every 30 minutes, so each run goes out
within about an hour of ECMWF publishing it.

Where each model comes from:

- ECMWF: the Google Cloud copy of ECMWF open data, 0.25 and 0.1 degree
  files with a JSON `.index` per step; only the wanted fields are
  downloaded (HTTP byte ranges, as ECMWF's own `ecmwf-opendata` package
  does).
- GFS: NOAA's copy on Amazon S3, 0.25 degree atmosphere and GFS-Wave
  files with a text `.idx` per step. GFS gusts are the gust at that
  moment; ECMWF's and ICON-EU's are the strongest since the previous time.
- No ocean currents in the weather models' files: each model's files hold
  only its own data. ECMWF's own currents (`sve`/`svn`) leave out the
  tide and are not read; Copernicus Marine's have files of their own.
- Copernicus Marine currents, each forecast on its own site
  (`forecast_builder/cmems.py`; needs a free Copernicus Marine account,
  secrets `COPERNICUSMARINE_SERVICE_USERNAME` and
  `COPERNICUSMARINE_SERVICE_PASSWORD`): the current a boat
  sails in, ocean circulation plus tide. The global forecast gives the
  two apart (`uo`+`utide`, `vo`+`vtide`), and its wave drift is left
  out. Its values are marked with the start of their hour, so the current on
  the hour is the mean of two. The North-West Shelf, Iberia-Biscay-Ireland and Mediterranean
  forecasts have the tide in their own surface currents. Moved to a
  regular grid by the nearest point. Band tiles and coast squares hold every
  hour of the week (the index's `hours`), because the tide turns within
  hours on every day. A time that fails twice is left out with a
  warning. Each build starts at 00 UTC that day and goes as far as the
  forecast reaches (10 days global and Iberia-Biscay-Ireland, 7 North-West
  Shelf, 5 Mediterranean). Copernicus updates each forecast once a day,
  around midday UTC; a build waits until the forecast reaches further
  than yesterday's (or 20 UTC), so it publishes the new one, not
  yesterday's again.
- Copernicus Marine coastal waves, built the same way
  (`forecast_builder/cmems.py`), at the times the weather models have. Checked
  against moored wave buoys near the coast in November and December 2026, they
  were closer than ECMWF's 0.1 degree waves; the Iberia-Biscay-Ireland wave
  forecast was not, so it isn't built.
- Rain (ECMWF and GFS): the average in mm an hour since the previous
  time, from each model's running total since the start of the run
  (`forecast_builder/rain.py`). ICON-EU and AROME files have no rain.
- Everyday weather (`forecast_builder/weather.py`, on its own site): temperature,
  cloud, rain and snow from ECMWF's main forecast, and the chance of rain from
  its ensemble, the same forecast run 50 times from slightly different
  starts. The chance is the share of the 50 with at least 0.2 mm, in the 3
  hours before each time and in the 24 hours before it (counted member by
  member, as the 24 hour chance can't be worked out from the 3 hour ones).
  If any member is missing the chance is left out, not guessed. Reading the
  50 members takes about 1 GB of memory and downloads about 650 MB.
- ICON-EU: DWD's open data server (or the Source Cooperative archive),
  moved from the model's triangles to a regular grid (shared with
  `packs/build_forecast_pack.py`).
- AROME: Meteo-France's open data on files.data.gouv.fr, the 0.025 degree
  "SP1" package, read message by message (the files have no index).

## Older code in packs/

The regional packs and 0.25 degree world tiles are no longer built; the
map files replace them. `packs/` still holds `latest_run.py` (the newest
run of each model), the site headers, and `build_forecast_pack.py`,
whose ICON-EU reader and regridder `forecast_builder/icon.py` uses.

Credits for each model are in the builder and in every file it writes:
NOAA (GFS; NOAA does not endorse any product), Meteo-France (AROME,
Licence Ouverte 2.0), ECMWF (CC BY 4.0) and DWD (ICON-EU, CC BY 4.0).

## Ship traffic density (`ais_builder/`)

A second, separate tool cuts ship traffic density maps, made from AIS
(the radio positions ships send), into small files: where ships spend
their time, so a map can show shipping lanes and a router can keep clear
of them. One source so far, on a site of its own:

| Source (`--source`) | Covers | Grid | Period | Licence |
| --- | --- | --- | --- | --- |
| EMODnet Human Activities, Vessel Density Map (`emodnet`) | European seas | 1 km (EPSG:3035) | newest complete year (yearly average, all ship types) | CC BY 4.0 |

Every square is put on a fine grid (0.01 degrees, about 1 km) and ranked
against all of its own source's squares with traffic: a **traffic
index** from 1 to 100 (80 means busier than 80 percent of them; 0 is no
traffic). The index is a relative routing cost, not a measurement, and
another source could be added without changing a reader. The files:

| File | What |
| --- | --- |
| `ais/index.json` | source, period, build time, bounds, tile list, average sizes, credits, and `hoursAtIndex` (the density where each index starts, to check the levels) (written last) |
| `ais/world.sfais.gz` | whole world at 0.2 degrees, each square the busiest fine square inside it |
| `ais/tiles/n50w005.sfais.gz` | 5 x 5 degree tiles on the source's fine grid (500 x 500), only where there is traffic |
| `run.json` | source, period and build time |

`leisure-emodnet` is EMODnet's map of leisure boats only (sailing vessels
and pleasure craft added together), in the same files and format. Many
small boats carry no AIS, so it shows less than there is. Its index is a
log scale of the hours, not a rank (`ais_builder/sfais.py`).

The World Bank / IMF worldwide map was a source until December 2026. It
is not used: many of its squares hold serial numbers, not counts of ships
(`ais_builder/sources.py`).

The SFAIS format (one byte per square, the index) is described at the
top of `ais_builder/sfais.py`. A build is
ranked at once; `--quick` ranks against the Channel box only.

```
python -m ais_builder OUT_DIR --source emodnet
python -m ais_builder OUT_DIR --source emodnet --quick     # English Channel only
python -m ais_builder OUT_DIR --source emodnet --input EMODnet_HA_Vessel_Density_allAvg.zip
```

EMODnet's yearly averages are
found in the attachments of its catalogue record. EMODnet says its 2024
year is short of satellite AIS from June, so 2024 is only used if no
newer complete year exists.

`.github/workflows/ais.yml` ("Ship traffic") builds both on the 1st of
January, April, July and October and publishes them to
`<prefix>-ais-<source>`, one site a source (same settings as the
forecasts; sites are created on their first publish). It can be run by
hand with **Run workflow**, for one source if wanted. Pull requests that
change the tool build the English Channel from the real downloads,
without publishing.

Credits, carried in every file's header: "EMODnet Human Activities,
Vessel Density Map (Cogea), https://emodnet.ec.europa.eu, CC BY 4.0". Cut down and coarsened from the
original.

## Tests

```
pip install pytest
python -m pytest
```

The tests use made-up fields, so they need no network.

## Scheduled builds and sites

`.github/workflows/forecasts.yml` wakes every 30 minutes, builds each
model whose newest run isn't online yet and publishes it to its own Cloudflare Pages site, named from one
setting, `SITE_PREFIX`:

| Site | Holds |
| --- | --- |
| `<prefix>-gfs-maps` | `maps/` (index, world files, band tiles): about 4,400 files |
| `<prefix>-ecmwf-maps` | `maps/` (index, world files and band tiles, from the 0.25 degree files; plus a copy of the coast site's `coast.json` for older readers): about 11,000 files |
| `<prefix>-ecmwf-coast` | `coast/` (the 0.1 degree coast squares) and `maps/` (their index and `coast.json`): about 10,800 files |
| `<prefix>-icon-maps` | `maps/` (index, `coast.json`) and `coast/`: about 1,230 files |
| `<prefix>-arome-maps` | `maps/` (index, `coast.json`) and `coast/` (two files a square) |
| `<prefix>-cmems-glo-maps` | `maps/` (index, world files, band tiles, `coast.json`) and `coast/`: about 17,600 files |
| `<prefix>-cmems-nws-maps`, `-cmems-ibi-maps`, `-cmems-med-maps` | `maps/` (index, `coast.json`) and `coast/` |
| `<prefix>-waves-nws-maps`, `-waves-bal-maps`, `-waves-med-maps` | `maps/` (index, `coast.json`) and `coast/` (waves only) |
| `<prefix>-wind-history` | ten years of recorded wind, not a forecast, built once a year: about 6,400 files ([docs/HISTORY.md](docs/HISTORY.md)); it has no `run.json` |
| `<prefix>-wind-history-fine` | the same record in finer detail for passages of a few days, built with it: about 12,000 files |
| `<prefix>-surge` | what the weather does to the height of the sea along the world's coasts, twice a day: one file and its index, made by `surge_builder/` ([docs/SURGE.md](docs/SURGE.md)) |
| `<prefix>-wave-history` | ten years of recorded waves, not a forecast, built with the winds: about 12,000 files |

Every other forecast site also has `run.json`, the model run it holds. A model whose
newest run is already online is skipped; a model that fails is not
published, so its site keeps the last good run. `scripts/build_model.sh`
does one model, and `scripts/build_currents.sh` one Copernicus forecast;
run them by hand with `--quick` for a fast check.

Settings (Settings > Secrets and variables > Actions):

- Secrets: `CLOUDFLARE_API_TOKEN` (Account > Cloudflare Pages > Edit) and
  `CLOUDFLARE_ACCOUNT_ID`; `COPERNICUSMARINE_SERVICE_USERNAME` and
  `COPERNICUSMARINE_SERVICE_PASSWORD` for the Copernicus currents and
  waves (the cmems-* and waves-* sites are skipped without them); `SEAL_KEY`, the private key
  that seals every file (`forecast_builder/seal.py`; files are written
  unsealed without it, or with an error in the log if it can't be read). The ship traffic workflow uses it too.
- Variable: `SITE_PREFIX` (for example `sf`).

Sites are created on their first publish. Without the settings everything
is built and nothing is published. Scheduled builds only run while the
repository is public, where GitHub Actions minutes are free. Tests run on
every pull request (`.github/workflows/tests.yml`).

To build by hand, use **Run workflow** on the Forecasts workflow. You can
name a run, list only some models (`models`, such as `ecmwf`), and tick
`rebuild` to build and publish again even if the newest run is already
online. That is useful after a change to the file format, such as a new
layer.

## Licence

The code is all rights reserved: see `LICENSE`. It may be viewed
here but not copied, changed or shared without permission. The data
in the files it builds keeps its own licences, below.

## Data credit

Every file carries its model's credit line in its header: ECMWF (CC BY
4.0), NOAA (GFS; NOAA does not endorse any product), DWD (ICON-EU, CC BY
4.0) and Meteo-France (AROME, Licence Ouverte 2.0). The cmems-* and
waves-* files carry "Generated using E.U. Copernicus Marine Service
Information" (Copernicus Marine Service licence: free, including
commercial use, with credit).

The surge file is made from NOAA STOFS-2D-Global (free to use with credit;
NOAA does not endorse any product); see docs/SURGE.md.

The wind and wave history files contain modified Copernicus Climate Change Service
information (ERA5, CC BY 4.0); see docs/HISTORY.md.

The ECMWF files contain ECMWF open data, licensed under CC BY 4.0. Copyright European
Centre for Medium-Range Weather Forecasts (ECMWF). ECMWF accepts no
liability for errors or omissions in the data. The files this tool makes
are cut down and rounded from ECMWF's forecast. Every file carries the
credit line in its header.
