# The surge file

What wind and air pressure do to the height of the sea along the world's
coasts, for the 180 hours after a run: the part a tide table leaves out.
Made by `surge_builder/` from NOAA's STOFS-2D-Global forecast.

- `surge.sfsurge.gz`: the figures (layout below).
- `index.json`: `{"run", "bytes", "credit"}`, to see if there is a newer one.

They are published twice a day as the site `<prefix>-surge`
(`.github/workflows/surge.yml`). NOAA finishes a run 7 to 8 hours after its
time.

## Layout (once unzipped, little-endian)

| Bytes | What |
| --- | --- |
| 8 | `SFSURGE1` |
| 4 | length of the header |
| header | JSON: `run`, `hours` (hours after the run), `unit` (metres in one step), `rows`, `cols`, `squares` (how many), `credit` |
| 4 x squares | each square's number, smallest first: `row * cols + col`, rows from 90 S, columns from 180 W, a quarter of a degree each |
| hours x squares | one signed byte for each hour of the first square, then of the next: height in units, -128 for no figure |

A square that isn't in the file never goes 0.25 m below its tide or 0.45 m above
it, or is out at sea: only squares within the 1 degree coast squares
(`forecast_builder/coast_squares.txt`) are looked at. A square with no point of
the model in it takes the average of those round it.

NOAA's own surge file (`fields.swl`) has a correction from tide gauges in it
that also moves the average level at many US places. We take the forecast
without the correction and take the tide away ourselves, so that only the
weather is left.

Data: NOAA STOFS-2D-Global, free to use with credit
(<https://registry.opendata.aws/noaa-gestofs>). NOAA does not endorse this
product. The real height of the sea can differ.
