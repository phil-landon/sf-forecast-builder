# Rain radar files

`python -m radar_builder OUT_DIR` (with `radar_builder/requirements.txt`)
writes where it is raining now, as weather radar sees it, and where that rain
should be over the next two hours. The Rain radar workflow publishes it on its
own site, `<prefix>-rain-radar`, about every quarter of an hour. A build takes
about half a minute and is about 2.5 MB in some 150 files (December 2026).

| Region | From | New picture | Licence |
| --- | --- | --- | --- |
| `uk` | Met Office UK radar composite, 1 km | every 15 minutes, about 5 minutes old | CC BY-SA 4.0, so these files are under it too |
| `us`, `us-alaska`, `us-hawaii`, `us-caribbean` | NOAA MRMS, about 1 km | every 2 minutes, about 3 minutes old | open, with credit |

A region is never mixed with another. One whose newest picture is over 45
minutes old, or that has none from a quarter of an hour before it, is left out.

## The next two hours

`radar_builder/move.py` follows the rain between the two newest pictures and
carries the newest one on along that way. Rain doesn't grow or die in it. Checked
on real pictures, on squares of about 4 km, with rain from 0.2 mm an hour:

| | Said to rain, and it did: UK (44 wet dates) | US (19) | Not moved: UK | US |
| --- | --- | --- | --- | --- |
| 30 minutes ahead | 71% | 75% | 57% | 68% |
| 1 hour | 58% | 65% | 48% | 58% |
| 2 hours | 44% | 53% | 36% | 47% |

Rain it missed was about as common as rain it was wrong about.

## Files

`radar/index.json`: `{"format": 1, "regions": [...]}`, each region with its `key`,
the `time` of its newest picture, its edges (`south`, `west`, `north`, `east`),
the names of its `tiles`, its `credit` and its `licence` (an address).

For each region, `radar/<region>/<tile>.sfradar.gz` holds 5 x 5 degrees, named
after the south west corner as the forecast tiles are, in squares of 0.02 degrees.
There is one for every tile any radar sees. `radar/<region>/wide.sfradar.gz` is
the whole region in squares 5 or 10 times as wide.

Inside the gzip:

```
bytes 0-7    "SFRADAR1"
bytes 8-11   header length N, little-endian uint32
bytes 12..   JSON header (N bytes, UTF-8)
then         one byte a square: [times][rows][cols]
```

The header has `region`, `time`, `minutes` (the times in the file, in minutes from
`time`: up to 0 seen by radar, above 0 worked out), `south` and `west` (the outer
edges of the corner square), `step` (degrees), `rows`, `cols`, `rates`, `credit` and
`licence`. Rows go north and columns east. A byte is a place in `rates` (mm an
hour); 255 is a square no radar sees, or whose rain would come from one. That is
not the same as dry.
