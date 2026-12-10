# Forecast builder

Cuts ECMWF's free open-data wind and wave forecast into small static files
that a map app can download and use offline.

ECMWF publishes its IFS forecast free under CC BY 4.0. Since the
20 October 2026 06 UTC run this includes the full 0.1 degree (about 9 km)
grid. This tool downloads only the six fields it needs from each run
(10 m wind both ways, gusts, significant wave height, peak wave period and
mean wave direction), using HTTP range requests, and writes three kinds of
file:

| Files | Grid | Times | Typical size |
| --- | --- | --- | --- |
| **World** (`main/world/r1/f006.sfwx.gz`, `r2/`): whole world, one file per time | 1 degree and 2 degrees, means of the 0.1 degree squares; wind and waves only | every 6 h to 7 days | about 97 KB (1 degree), 31 KB (2 degrees) per time |
| **Band tiles** (`main/band/n50w005.h168.sfwx.gz`): 5 x 5 degree tiles with sea | 0.5 degrees | every 3 h to 48 h, then every 6 h to 168 h | about 17 KB (`h168`), 8 KB (`h48`) |
| **Coast squares** (`coast/coast/n50w002.sfwx.gz`): 1 x 1 degree squares with sea and land within one square | 0.1 degrees | as the band tiles | about 13 KB |

Plus two index files in `main/`: `ecmwf-0p1.json` (the run, times, band
tile names, average sizes, credits) and `coast.json` (coast square names).
The index is written last, so a reader never sees a new index before its
files. Names give the south-west corner: `n50w005` is 50 N, 5 W.

About 2,000 band tiles and 10,700 coast squares are made per run. `main/`
and `coast/` are separate folders so each can go on a static host with a
file-count limit (for example Cloudflare Pages, 20,000 files).

The file format is described in [docs/FORMAT.md](docs/FORMAT.md).

## Running it

```
pip install -r requirements.txt
python -m forecast_builder OUT_DIR                 # newest complete run, 7 days
python -m forecast_builder OUT_DIR --run 2026-12-09T12 --hours 48
python -m forecast_builder OUT_DIR --hours 6 --band n50w005 --coast n50w002   # quick try
```

A full run downloads about 540 MB, needs about 4 GB of memory, and takes
about 2 minutes on a 4-core machine (writing about 200 MB of files).

Only the 00 and 12 UTC runs are used: the 06 and 18 UTC runs stop at 90
hours. The 0.1 degree files appear about 2 hours after the 0.25 degree
ones, so a run is usually complete about 9 to 10 hours after its time.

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
| `<prefix>-gfs-maps` | `packs/<area>/gfs.sfwx` (and trimmed versions), `tiles/gfs.json` and `tiles/gfs/` |
| `<prefix>-ecmwf-maps` | `packs/<area>/ecmwf.sfwx`, `tiles/ecmwf.json` and `tiles/ecmwf/`, and `maps/` (the 0.1 degree index, world files and band tiles) |
| `<prefix>-ecmwf-coast` | `coast/` (the 0.1 degree coast squares) |
| `<prefix>-icon-maps` | `packs/<area>/icon-eu.sfwx`, `tiles/icon-eu.json` and `tiles/icon-eu/` |
| `<prefix>-arome-maps` | `packs/<area>/arome.sfwx` |

Every site also has `run.json`, the model run it holds. A model whose
newest run is already online is skipped; a model that fails is not
published, so its site keeps the last good run. `scripts/build_model.sh`
does one model; run it by hand with `--quick` for a fast check.

Settings (Settings > Secrets and variables > Actions):

- Secrets: `CLOUDFLARE_API_TOKEN` (Account > Cloudflare Pages > Edit) and
  `CLOUDFLARE_ACCOUNT_ID`.
- Variables: `SITE_PREFIX` (for example `sf`), and optionally `PACK_AREAS`
  (default `solent`).

Sites are created on their first publish. Without the settings everything
is built and nothing is published. Scheduled builds only run while the
repository is public, where GitHub Actions minutes are free. Tests run on
every pull request (`.github/workflows/tests.yml`).

## Data credit

The 0.1 degree files contain ECMWF open data, licensed under CC BY 4.0. Copyright European
Centre for Medium-Range Weather Forecasts (ECMWF). ECMWF accepts no
liability for errors or omissions in the data. The files this tool makes
are cut down and rounded from ECMWF's forecast. Every file carries the
credit line in its header.
