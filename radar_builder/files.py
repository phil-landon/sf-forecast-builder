"""The radar files (docs/RADAR.md): a small header and one byte a square."""

import gzip
import json
import struct

import numpy as np

from .sources import mean_known

MAGIC = b"SFRADAR1"
# mm an hour: what each byte stands for. Closer together where rain is light.
RATES = [0, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6.5, 8, 10, 12, 16, 24, 32, 48, 64, 100]
NONE = 255


def coded(rain):
    """Bytes for [rain], to the nearest of RATES."""
    middles = [(a + b) / 2 for a, b in zip(RATES, RATES[1:])]
    out = np.searchsorted(middles, np.nan_to_num(rain), side="right").astype(np.uint8)
    out[np.isnan(rain)] = NONE
    return out


def pack(region, time, minutes, south, west, step, cube):
    head = {"region": region.key, "time": time.strftime("%Y-%m-%dT%H:%M:00Z"),
            "minutes": minutes, "south": south, "west": west, "step": step,
            "rows": cube.shape[1], "cols": cube.shape[2], "rates": RATES,
            "credit": region.credit, "licence": region.licence}
    text = json.dumps(head, separators=(",", ":")).encode()
    return gzip.compress(MAGIC + struct.pack("<I", len(text)) + text + cube.tobytes(), 9, mtime=0)


def unpack(data):
    """(header, bytes as [times][rows][cols])."""
    data = gzip.decompress(data)
    if data[:8] != MAGIC:
        raise ValueError("Not a radar file")
    n = struct.unpack("<I", data[8:12])[0]
    head = json.loads(data[12:12 + n])
    return head, np.frombuffer(data[12 + n:], np.uint8).reshape(
        len(head["minutes"]), head["rows"], head["cols"])


def tile_name(south, west):
    return "%s%02d%s%03d" % ("n" if south >= 0 else "s", abs(south),
                             "e" if west >= 0 else "w", abs(west))


TILE = 5


def cut(region, frames):
    """(name, south, west, cube) for each 5 degree tile some radar sees."""
    g, n = region.grid, round(TILE / region.grid.step)
    cube = np.stack([coded(f) for f in frames])
    first_r = round((g.south % TILE) / g.step)
    first_c = round((g.west % TILE) / g.step)
    whole = np.full((len(cube), -(-(first_r + g.rows) // n) * n, -(-(first_c + g.cols) // n) * n),
                    NONE, np.uint8)
    whole[:, first_r:first_r + g.rows, first_c:first_c + g.cols] = cube
    south, west = round(g.south - g.south % TILE), round(g.west - g.west % TILE)
    for r in range(whole.shape[1] // n):
        for c in range(whole.shape[2] // n):
            part = whole[:, r * n:(r + 1) * n, c * n:(c + 1) * n]
            if (part != NONE).any():
                yield tile_name(south + r * TILE, west + c * TILE), south + r * TILE, west + c * TILE, part


def overview(region, frames):
    """The whole region in fewer, larger squares, each the mean of its own."""
    n, g = region.wide, region.grid
    out = []
    for f in frames:
        r, c = g.rows // n * n, g.cols // n * n
        four = f[:r, :c].reshape(r // n, n, c // n, n).transpose(0, 2, 1, 3).reshape(r // n, c // n, -1)
        out.append(coded(mean_known(list(np.moveaxis(four, -1, 0)))))
    return np.stack(out)
