"""Moves a radar picture on along the way its rain is going.

Two pictures a quarter of an hour apart give the way and the speed (dense
optical flow, smoothed over about 100 km, as rain moves in one stream). The
newest picture is then carried along it. Rain neither grows nor dies here, which
is why it is worth less the further ahead it goes. Checked on 44 wet days in the
UK and 19 in the US (docs/RADAR.md).
"""

import cv2
import numpy as np

# Squares of the motion's own grid, in squares of the picture.
COARSE = 2
# In squares of the motion's grid (about 4 km).
SMOOTH = 15


def shades(rain):
    """Rain as shades of grey, light rain as clear as heavy."""
    v = np.log10(np.maximum(np.nan_to_num(rain), 0.03))
    return ((v - np.log10(0.03)) / 3.2 * 255).clip(0, 255).astype(np.uint8)


def halved(a, n):
    r, c = a.shape[0] // n * n, a.shape[1] // n * n
    return np.nan_to_num(a[:r, :c]).reshape(r // n, n, c // n, n).mean((1, 3))


def motion(before, after):
    """How far each square's rain went between two pictures: [rows][cols][2],
    in squares to the east and to the north, on the motion's grid."""
    a, b = (cv2.GaussianBlur(shades(halved(p, COARSE)), (0, 0), 1) for p in (before, after))
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 5, 15, 5, 7, 1.5,
                                        cv2.OPTFLOW_FARNEBACK_GAUSSIAN)
    # Only where there is rain to follow; dry places take the way of the rain
    # nearest to them.
    wet = (np.maximum(a, b) > 10).astype(np.float32)
    known = cv2.GaussianBlur(wet, (0, 0), SMOOTH) + 1e-3
    mean = (flow * wet[..., None]).sum((0, 1)) / max(wet.sum(), 1)
    return COARSE * np.dstack([
        (cv2.GaussianBlur(flow[..., k] * wet, (0, 0), SMOOTH) + 1e-3 * mean[k]) / known
        for k in (0, 1)]).astype(np.float32)


def carried(rain, flow, steps):
    """[rain] after each of 1 to [steps] times the time [flow] is for. NaN
    where it comes from a place no radar sees."""
    rows, cols = rain.shape
    fr, fc = flow.shape[:2]
    y, x = np.mgrid[0:fr, 0:fc].astype(np.float32)
    at_x, at_y = x.copy(), y.copy()
    whole_y, whole_x = np.mgrid[0:rows, 0:cols].astype(np.float32)
    middle = lambda v: (v + 0.5) / COARSE - 0.5
    known = np.isfinite(rain).astype(np.float32)
    filled = np.nan_to_num(rain).astype(np.float32)
    for _ in range(steps):
        # Back along the way the rain came, a step at a time.
        there = cv2.remap(flow, at_x, at_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        at_x, at_y = at_x - there[..., 0] / COARSE, at_y - there[..., 1] / COARSE
        gone = np.dstack([(at_x - x) * COARSE, (at_y - y) * COARSE])
        gone = cv2.remap(gone, middle(whole_x), middle(whole_y), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        mx, my = whole_x + gone[..., 0], whole_y + gone[..., 1]
        out = cv2.remap(filled, mx, my, cv2.INTER_LINEAR, borderValue=0)
        seen = cv2.remap(known, mx, my, cv2.INTER_LINEAR, borderValue=0)
        yield np.where(seen > 0.99, out, np.nan)
