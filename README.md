# Forecast builder

Cuts free open-data wind, rain, wave and ocean current forecasts from
weather and ocean models into
small static files that a map app can download and use offline. Every
model is cut the same way, into up to three kinds of file:

| Files | What | Times |
| --- | --- | --- |
| **World** (`main/world/r1/f006.sfwx.gz`, `r2/`) | whole world, one file per time, 1 and 2 degrees (means of the model's squares); wind, rain, waves and currents only | every 6 h |
| **Band tiles** (`main/band/n50w005.h168.sfwx.gz`, `.h48`) | 5 x 5 degree tiles with sea, 0.5 degrees, for the area round a route | every 3 h to 48 h, then every 6 h |
| **Coast squares** (`coast/coast/n50w002.sfwx.gz`) | 1 x 1 degree squares with sea and land within one square, at the model's full grid | as the band tiles |

Which model gets what (`forecast_builder/models.py`), with sizes measured
on real runs (9 and 10 December 2026):

| Model | World | Band tiles | Coast squares | Ahead | Run time |
| --- | --- | --- | --- | --- | --- |
| ECMWF IFS (`--model ecmwf`) | 146 / 45 KB a time (with currents and rain) | 2,186 tiles, 17 KB (`h168`), 8 KB (`h48`) | 10,814 at 0.1 degrees (about 9 km), 13 KB | 7 days | about 2 min |
| NOAA GFS (`gfs`) | 108 / 34 KB a time (with rain) | 2,161 tiles, 16 KB / 8 KB | none | 7 days | under 1 min |
| DWD ICON-EU (`icon`) | none | none | 1,228 at 0.0625 degrees (about 7 km), 16 KB; wind and gusts only | 5 days | under 1 min |
| Copernicus Marine global currents (`cmems-glo`) | 1 and 2 degrees | 0.5 degrees | 1/12 degree (about 9 km), every hour for 2 days | 7 days | to be measured |
| Copernicus Marine North-West Shelf (`cmems-nws`) | none | none | 0.02 degrees (from about 1.5 km), every hour for 2 days | 7 days | to be measured |
| Copernicus Marine Iberia-Biscay-Ireland (`cmems-ibi`) | none | none | 0.025 degrees (from about 2.5 km), every hour for 2 days | 7 days | to be measured |
| Copernicus Marine Mediterranean (`cmems-med`) | none | none | 0.04 degrees (from about 4 km), every hour for 2 days | 7 days | to be measured |
| Meteo-France AROME (`arome`) | none | none | 243 squares in 37.5 to 55.4 N, 12 W to 16 E at 0.025 degrees (about 2.5 km), 56 KB; wind and gusts only; plus an hourly version `<square>.s1.sfwx.gz`, 158 KB | 2 days | about 2.5 min |

The coast squares of ICON-EU and AROME are the ECMWF list
(`forecast_builder/coast_squares.txt`, from ECMWF's land-sea mask) cut to
each model's area, so every model's squares have the same names.

Each run also writes, in `main/`, `index.json` (the run, times, which
files exist, average sizes, credits, and `coastBase`, where the coast
squares are published) and, for models with coast squares, `coast.json`
(their names). ECMWF's index is also written as `ecmwf-0p1.json`. The
index is written last, so a reader never sees a new index before its
files. Names give the south-west corner: `n50w005` is 50 N, 5 W. `main/`
and `coast/` are separate folders so each can go on a static host with a
file-count limit (for example Cloudflare Pages, 20,000 files).

The file format is described in [docs/FORMAT.md](docs/FORMAT.md).

## Running it

```
pip install -r requirements.txt
python -m forecast_builder OUT_DIR                 # ECMWF, newest complete run, 7 days
python -m forecast_builder OUT_DIR --model gfs     # or icon, arome
python -m forecast_builder OUT_DIR --run 2026-12-09T12 --hours 48
python -m forecast_builder OUT_DIR --hours 6 --band n50w005 --coast n50w002   # quick try
```

A full ECMWF run downloads about 540 MB, needs about 4 GB of memory, and
takes about 2 minutes on a 4-core machine (writing about 200 MB of files).
Only its 00 and 12 UTC runs are used: the 06 and 18 UTC runs stop at 90
hours. The 0.1 degree files appear about 2 hours after the 0.25 degree
ones, so a run is usually complete about 9 to 10 hours after its time.

Where each model comes from:

- ECMWF: the Google Cloud copy of ECMWF open data, 0.1 degree files with
  a JSON `.index` per step.
- GFS: NOAA's copy on Amazon S3, 0.25 degree atmosphere and GFS-Wave
  files with a text `.idx` per step. GFS gusts are the gust at that
  moment; ECMWF's and ICON-EU's are the strongest since the previous time.
- Ocean currents in the ECMWF and GFS files: with Copernicus Marine
  credentials (secrets `COPERNICUSMARINE_SERVICE_USERNAME` and
  `COPERNICUSMARINE_SERVICE_PASSWORD`, a free account) both take their
  surface currents from the Copernicus Marine global ocean forecast
  (GLOBAL_ANALYSISFORECAST_PHY_001_024, "surface merged currents": ocean
  circulation plus tide plus wave drift, 1/12 degree, hourly, 10 days),
  read with the `copernicusmarine` toolbox (`forecast_builder/copernicus.py`):
  the nearest point on ECMWF's 0.1 degree grid, a 3 x 3 average on GFS's
  0.25 degree grid. Without the credentials, or if Copernicus fails, the
  files have no currents: ECMWF's own (`sve`/`svn`) are not used, as
  they leave out the tide. Files with them carry the Copernicus credit.
- Copernicus Marine currents, each forecast on its own site
  (`forecast_builder/cmems.py`; same credentials): the current a boat
  sails in, ocean circulation plus tide. The global forecast gives the
  two apart (`uo`+`utide`, `vo`+`vtide`), and its wave drift is left
  out; the North-West Shelf, Iberia-Biscay-Ireland and Mediterranean
  forecasts have the tide in their own surface currents. Moved to a
  regular grid by the nearest point. Coast squares hold every hour to 48
  hours, then the usual times (`coastHours` in the index), because the
  tide turns within hours. A time that fails twice is left out with a
  warning. Each build uses the forecast from 00 UTC that day.
- Rain (ECMWF and GFS): the average in mm an hour since the previous
  time, from each model's running total since the start of the run
  (`forecast_builder/rain.py`). ICON-EU and AROME files have no rain.
- ICON-EU: DWD's open data server (or the Source Cooperative archive),
  moved from the model's triangles to a regular grid (shared with
  `packs/build_forecast_pack.py`).
- AROME: Meteo-France's open data on files.data.gouv.fr, the 0.025 degree
  "SP1" package, read message by message (the files have no index).

## Regional packs and 0.25 degree world tiles

`packs/` holds two older builders that the same repository runs:

- `packs/build_forecast_pack.py`: one small forecast pack per model for a
  named area (GFS and GFS-Wave, Meteo-France AROME, ECMWF 0.25 degree,
  DWD ICON-EU), plus trimmed versions for slow connections.
- `packs/build_world_tiles.py`: 5 degree world tiles at 0.25 degrees for
  GFS and ECMWF, and European tiles for ICON-EU.

They write the same SFWX format and are published with the rest (see
below). Run one by hand like this:

```
python packs/build_forecast_pack.py out/solent/gfs.sfwx --area solent --model gfs --hours 12
python packs/build_world_tiles.py out/world-ecmwf --model ecmwf --hours 12 --only n50w005
```

Credits for each model are in the builders and in every file they write:
NOAA (GFS; NOAA does not endorse any product), Meteo-France (AROME,
Licence Ouverte 2.0), ECMWF (CC BY 4.0) and DWD (ICON-EU, CC BY 4.0).

## Tests

```
pip install pytest
python -m pytest
```

The tests use made-up fields, so they need no network.

## Scheduled builds and sites

`.github/workflows/forecasts.yml` builds each model after its runs come
out and publishes it to its own Cloudflare Pages site, named from one
setting, `SITE_PREFIX`:

| Site | Holds |
| --- | --- |
| `<prefix>-gfs-maps` | `packs/<area>/gfs.sfwx` (and trimmed versions), `tiles/gfs.json` and `tiles/gfs/`, and `maps/` (index, world files, band tiles): about 13,000 files |
| `<prefix>-ecmwf-maps` | `packs/<area>/ecmwf.sfwx`, `tiles/ecmwf.json` and `tiles/ecmwf/`, and `maps/` (the 0.1 degree index, world files and band tiles): about 13,000 files |
| `<prefix>-ecmwf-coast` | `coast/` (the 0.1 degree coast squares): about 10,800 files |
| `<prefix>-icon-maps` | `packs/<area>/icon-eu.sfwx`, `tiles/icon-eu.json` and `tiles/icon-eu/`, `maps/` (index, `coast.json`) and `coast/`: about 1,700 files |
| `<prefix>-arome-maps` | `packs/<area>/arome.sfwx`, `maps/` (index, `coast.json`) and `coast/` (two files a square) |
| `<prefix>-cmems-glo-maps` | `maps/` (index, world files, band tiles, `coast.json`) and `coast/`: about 15,000 files |
| `<prefix>-cmems-nws-maps`, `-cmems-ibi-maps`, `-cmems-med-maps` | `maps/` (index, `coast.json`) and `coast/` |

Every site also has `run.json`, the model run it holds. A model whose
newest run is already online is skipped; a model that fails is not
published, so its site keeps the last good run. The exception is the
map files of GFS, ICON-EU and AROME, which are newer: if only they fail,
the packs and tiles are still published, without them (with a warning in
the run's log). `scripts/build_model.sh`
does one model, and `scripts/build_currents.sh` one Copernicus forecast;
run them by hand with `--quick` for a fast check.

Settings (Settings > Secrets and variables > Actions):

- Secrets: `CLOUDFLARE_API_TOKEN` (Account > Cloudflare Pages > Edit) and
  `CLOUDFLARE_ACCOUNT_ID`; `COPERNICUSMARINE_SERVICE_USERNAME` and
  `COPERNICUSMARINE_SERVICE_PASSWORD` for the Copernicus currents (the
  cmems-* sites are skipped without them).
- Variables: `SITE_PREFIX` (for example `sf`), and optionally `PACK_AREAS`
  (default `solent`).

Sites are created on their first publish. Without the settings everything
is built and nothing is published. Scheduled builds only run while the
repository is public, where GitHub Actions minutes are free. Tests run on
every pull request (`.github/workflows/tests.yml`).

To build by hand, use **Run workflow** on the Forecasts workflow. You can
name a run, list only some models (`models`, such as `ecmwf`), and tick
`rebuild` to build and publish again even if the newest run is already
online. That is useful after a change to the file format, such as a new
layer.

## Data credit

Every file carries its model's credit line in its header: ECMWF (CC BY
4.0), NOAA (GFS; NOAA does not endorse any product), DWD (ICON-EU, CC BY
4.0) and Meteo-France (AROME, Licence Ouverte 2.0). The cmems-* files,
and ECMWF and GFS files with currents, carry "Generated using E.U. Copernicus Marine Service
Information" (Copernicus Marine Service licence: free, including
commercial use, with credit).

The ECMWF files contain ECMWF open data, licensed under CC BY 4.0. Copyright European
Centre for Medium-Range Weather Forecasts (ECMWF). ECMWF accepts no
liability for errors or omissions in the data. The files this tool makes
are cut down and rounded from ECMWF's forecast. Every file carries the
credit line in its header.
