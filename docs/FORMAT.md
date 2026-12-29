# SFWX file format, version 2

Every file this tool writes is an SFWX forecast file, gzipped.

```
bytes 0-3   "SFWX"
bytes 4-5   version, little-endian uint16 (2)
bytes 6-9   header length N, little-endian uint32
bytes 10..  JSON header (N bytes, UTF-8)
then        one block of little-endian int16 values per layer
```

## Header

```json
{
  "provider": "ecmwf-band", "model": "ECMWF", "format": 1, "kind": "band",
  "run": "2026-12-09T12:00:00Z", "created": "2026-12-09T22:10:00Z",
  "area": {"key": "band-n50w005", "name": "ECMWF 0.5 degree",
           "south": 50, "north": 55, "west": -5, "east": 0},
  "hours": [0, 3, 6],
  "credits": ["..."], "notes": ["..."],
  "layers": [
    {"name": "wind_u", "units": "m/s", "scale": 0.1, "encoding": "delta",
     "grid": {"lat0": 50.0, "lon0": -5.0, "dlat": 0.5, "dlon": 0.5, "rows": 11, "cols": 11},
     "offset": 0, "bytes": 726}
  ]
}
```

- `kind`: `world`, `band` or `coast`.
- `provider`: `<model>-map` (world files), `<model>-band` (band tiles) or
  `<model>-coast` (coast squares), so a reader can tell the grids apart
  from the file alone. Models: `ecmwf`, `gfs`, `icon` (ICON-EU) and
  `arome`. The index lists these under `providers`.
- `hours`: forecast hours after `run`, one per time in each block.
- `format`: bumped when readers need to know about a change.

## Layers

ICON-EU and AROME have only the three wind layers. ECMWF and GFS have
rain. Only the Copernicus Marine models (`cmems-*`) have the current
layers, and nothing else; its wave forecasts (`waves-*`) have only the
three wave layers.

| Name | Meaning | Units | Scale (band, coast) | Scale (world) |
| --- | --- | --- | --- | --- |
| `wind_u` | 10 m wind towards the east | m/s | 0.1 | 0.5 |
| `wind_v` | 10 m wind towards the north | m/s | 0.1 | 0.5 |
| `gust` | strongest 10 m gust since the previous time (none at hour 0); for GFS the gust at that moment | m/s | 0.2 | not kept |
| `wave_height` | significant wave height | m | 0.1 | 0.2 |
| `wave_period` | peak wave period | s | 0.5 | not kept |
| `wave_from` | direction waves come from, clockwise from north (ECMWF mean, GFS peak) | degrees | 5 | 10 |
| `current_u` | ocean surface current towards the east (Copernicus Marine: ocean circulation plus tide, no wave drift) | m/s | 0.05 | 0.1 |
| `current_v` | ocean surface current towards the north (as `current_u`) | m/s | 0.05 | 0.1 |
| `rain` | average rain (all precipitation, as water) since the previous time (none at hour 0), from the model's running total (ECMWF `tp`, GFS `APCP`) | mm/h | 0.1 | 0.1 |

The everyday weather files (`ecmwf-weather-band`, tile `h120` only) hold these
layers, on land as well as at sea, every 3 hours:

| Name | Meaning | Units | Scale |
| --- | --- | --- | --- |
| `temperature` | air temperature 2 m above the ground, at that moment | degC | 0.5 |
| `cloud` | share of the sky covered by cloud, at that moment | % | 5 |
| `rain` | as above | mm/h | 0.1 |
| `snow` | the part of `rain` that falls as snow, as water (none at hour 0) | mm/h | 0.1 |
| `rain_chance` | share of ECMWF's 50 ensemble forecasts with at least 0.2 mm since the previous time (none at hour 0) | % | 5 |
| `rain_chance_day` | the same for the 24 hours before (none before hour 24) | % | 5 |
| `wind_u`, `wind_v` | as above | m/s | 0.5 |

## Blocks

Each block holds `times x rows x cols` values. Row 0 is the south edge
(`lat0`), each next row `dlat` further north; column 0 is the west edge
(`lon0`), each next column `dlon` further east. Edges are included, so a
5 degree tile at 0.5 degrees has 11 x 11 points and neighbouring tiles
share their edge points.

A value `v` means `v * scale` in the layer's units. `-32768` means no data
(land for waves, or a time the model didn't provide).

With `"encoding": "delta"`, each row is stored as its first value followed
by the change from one square to the next, skipping missing squares (a
missing square stays `-32768` and the next value is the change from the
last square that had one). Decode by adding up along the row.
`forecast_builder/sfwx.py` has a writer and a reader.

## Seal

When the build has a key (the `SEAL_KEY` secret), every file ends, inside
the gzip, with a 76-byte seal after its last block:

```
bytes 0-3    "SEAL"
bytes 4-11   key ID: the first 8 bytes of the SHA-256 of the 32-byte public key
bytes 12-75  Ed25519 signature of every byte of the file before the seal
```

Readers find the blocks through the header's offsets, so they skip the
seal and need no change. A device given a file by another device (with
no internet to fetch it again) checks the seal with the public key it
already holds and doesn't use a file whose seal is missing or doesn't
match. The ship traffic files (`ais_builder/sfais.py`) are sealed the
same way. `forecast_builder/seal.py` writes and checks seals.

## Index (`main/index.json`)

One per model and run, written after every other file. ECMWF's main one
(world files and band tiles) is also written as `ecmwf-0p1.json`; its
coast squares have an index of their own on their own site.

| Field | Meaning |
| --- | --- |
| `provider` | the model run's source: `ecmwf-0p25` (ECMWF world files and band tiles), `ecmwf-0p1` (ECMWF coast squares), `ecmwf-weather` (everyday weather), `gfs`, `icon-eu`, `arome` or a Copernicus forecast |
| `model`, `format`, `run`, `created`, `credits` | as in the files |
| `hours` | the forecast hours of the band tiles and coast squares (3-hourly to 48, then 6-hourly) |
| `worldHours`, `worldDegrees` | the world files: `world/r<degrees>/f<hour>.sfwx.gz`; empty when the model has none |
| `bandDegrees`, `bandStep`, `bandVersions`, `bandTiles` | the band tiles: `band/<tile>.h<version>.sfwx.gz`, each version holding the hours up to it (48, 120, 168, 240 and 360, up to the model's end); `null` or empty when the model has none |
| `coastHours` | the forecast hours of the coast squares, when they stop before `hours` (ECMWF's stop at 168); empty when the model has none |
| `coastStep`, `coastFile`, `coastBase` | the coast squares: their names are in `coastFile` (`coast.json`, `"squares"`), each at `<coastBase><square>.sfwx.gz`; `coastBase` is an address, or a path relative to the index |
| `coastVersions` | extra versions of every coast square, by name, with their hours: AROME has `"s1"` (every hour), at `<coastBase><square>.s1.sfwx.gz` |
| `area` | the model grid's south, north, west and east edges |
| `averageBytes` | average gzipped size of each kind of file (`world.r1`, `band.h168`, `coast`, `coast.s1`, ...) |
| `providers` | the provider of each kind of file (`world`, `band`, `coast`) |
| `tail` | only for an ECMWF 06 or 18 UTC run, which stops at 144 hours: `{"run", "fromHour"}`, the earlier run the hours from `fromHour` on come from (the same moments, 6 hours further into that run). Files holding those hours say so in their notes |
