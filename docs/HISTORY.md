# Wind and wave history files

`python -m history_builder` cuts ten whole years of recorded wind (the
ERA5 reanalysis, 6-hourly, read from the public copy on Google Cloud) into
small [SFWX](FORMAT.md) files. They are a record, never a forecast, and
every file says so in its notes.

| File | What | Size (December, measured) |
| --- | --- | --- |
| `map/<MM>.sfwx.gz` | one month, whole world at 1 degree | 570 KB |
| `map/year.sfwx.gz` | the middle wind speed of each month, whole world at 1 degree | |
| `winds/<MM>-<half>/<tile>.sfwx.gz` | every 6-hourly wind of half a month, each year apart, 15 x 15 degree tiles at 1.5 degrees | 94 KB on average, 265 tiles |
| `index.json` | the years, parts, tiles and credits; written last | |

About 6,400 files and 600 MB in all.

## Month files

`kind` is `map`; `month` and `years` are in the header. One value per
point (`hours` is `[0]`). Points on land more than one step from the sea
have no data.

| Layer | Meaning | Units |
| --- | --- | --- |
| `speed_mean`, `speed_p10`, `speed_p50`, `speed_p90` | average speed; the speed that 10, 50 and 90 % of the times stay under | m/s |
| `share_n`, `share_ne` ... `share_nw` | share of the time the wind comes from that direction | % |
| `speed_n` ... `speed_nw` | average speed when it does (no data: never) | m/s |
| `calm` | share under 1.5 m/s, which has no direction; with the eight shares it makes 100 % | % |
| `strong`, `gale` | share of force 6 and over (10.8 m/s), and of force 8 and over (17.2 m/s) | % |

`map/year.sfwx.gz` has one layer, `speed_p50`; its `hours` 0 to 11 are
January to December.

## Half-month tiles

`kind` is `winds`. A part such as `01-2` starts on the day in `start`
(`01-16`) and runs to the first time of the next part, so parts meet.
`hours` count from the start. Each year has its own two layers,
`wind_u_2016` and `wind_v_2016`, as in the forecast files. 29 February is
left out. January to March also hold the year after the last whole one,
so a passage that leaves in December of any year can run on into the next.

## Fine files

On a site of their own, for passages of a few days:
`winds/<MM>/<tile>.sfwx.gz` holds every 3-hourly wind of a whole month at
0.75 degrees, each year apart, in 7.5 x 7.5 degree tiles. A tile is named
by its south-west corner without the half degree (37.5 N 7.5 W is
`n37w007`). Its `index.json` is like the other one, with a part for each
month. Months meet, 29 February is left out, and January to March hold the
extra year, as above.

Reading the wind along ten passages in November, the 1.5 degree, 6-hourly
tiles have 81 % of the hours of force 6 and over that the full record has,
65 % of force 7 and 52 % of force 8. These have 91 %, 78 % and 83 %.

## Wave files

On a site of their own, `<prefix>-wave-history`, from the same record:

- `map/<MM>.sfwx.gz`: one month, whole world at 1 degree, one value per
  point as in the wind's month files. `height_mean`, `height_p10`,
  `height_p50`, `height_p90` (m, the significant height of wind waves and
  swell together), `period_mean` (s), `over_0_5` to `over_6` (% of the time
  the waves were at least 0.5, 1, 1.5, 2, 2.5, 3, 4, 5 and 6 m), and
  `share_n` ... and `height_n` ... for the eight directions the waves come
  from. `map/year.sfwx.gz` has `height_p50` for the twelve months.
- `waves/<MM>/<tile>.sfwx.gz`: every 6-hourly sea of a month at 0.75
  degrees, each year apart, in the fine files' tiles: `wave_height_2016`
  (0.1 m), `wave_period_2016` (peak period, 1 s) and `wave_from_2016` (15
  degrees). January to March hold the extra year, as above.
- `index.json`: `tiles` are the tiles every month has; `some` lists the
  others by month, as sea ice closes some waters.

Points on land have no data, nor has any place that is under ice more than
half of the month. Small sheltered waters (the Solent) have none either.

Waves change slowly, so 6 hours and 0.75 degrees are enough. On passages of
100 to 400 nautical miles, thinned to 1 degree, the same trips met 2.5 m
waves as on the full grid in 98 % of cases; at 1.5 degrees one in six of
the rough trips to southern Ireland was missed.

## What to watch

ERA5's grid is about 31 km, and it tends to read low in gales and near
coasts and mountains. Against buoys its highest waves are about 9 % low on
average (doi 10.1038/s43247-023-00819-0). The final record runs about three months behind.

## Running it

```
python -m history_builder OUT --month 1    # each month, about 3 minutes
python -m history_builder OUT --finish     # the index, once all 12 are there
python -m history_builder OUT --month 2 --quick    # one year, one tile
```

Add `--fine` for the fine files or `--waves` for the wave files, each in a
folder of their own.

`.github/workflows/history.yml` does it once a year (10 July) or by hand,
and publishes `<prefix>-wind-history`, `<prefix>-wind-history-fine` and
`<prefix>-wave-history`.

## Credit

Contains modified Copernicus Climate Change Service information (ERA5
hourly data on single levels, CC BY 4.0). Neither the European Commission
nor ECMWF is responsible for any use that may be made of it.
