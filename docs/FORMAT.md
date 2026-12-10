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
- `provider`: `ecmwf-map` (world files), `ecmwf-band` (band tiles) or
  `ecmwf-coast` (coast squares), so a reader can tell the grids apart from
  the file alone. The index `ecmwf-0p1.json` keeps `"provider":
  "ecmwf-0p1"` and lists these under `providers`.
- `hours`: forecast hours after `run`, one per time in each block.
- `format`: bumped when readers need to know about a change.

## Layers

| Name | Meaning | Units | Scale (band, coast) | Scale (world) |
| --- | --- | --- | --- | --- |
| `wind_u` | 10 m wind towards the east | m/s | 0.1 | 0.5 |
| `wind_v` | 10 m wind towards the north | m/s | 0.1 | 0.5 |
| `gust` | strongest 10 m gust since the previous time (none at hour 0) | m/s | 0.2 | not kept |
| `wave_height` | significant wave height | m | 0.1 | 0.2 |
| `wave_period` | peak wave period | s | 0.5 | not kept |
| `wave_from` | mean direction waves come from, clockwise from north | degrees | 5 | 10 |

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
