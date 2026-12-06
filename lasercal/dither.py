"""Error diffusion for dot patterns (dither sheets and the light-gap ladder).

The calibration patches and the images ``apply`` writes use the *same*
serpentine Floyd-Steinberg diffusion, so dots in an image cluster the way they
did on the measured ladder. That matters on a laser: a pair of touching dots
burns much darker than two separate ones.
"""

from __future__ import annotations

import numpy as np


def error_diffusion(coverage: np.ndarray, fixed_on: np.ndarray | None = None,
                    fixed_off: np.ndarray | None = None) -> np.ndarray:
    """Boolean dot mask for a coverage field in [0, 1] (serpentine Floyd-Steinberg).

    Pixels in ``fixed_on`` / ``fixed_off`` are forced on / off, and the error
    reaching them is dropped, so it can't leak between regions (for example
    out of a dithered highlight into pure white).
    """
    cov = np.asarray(coverage, dtype=float)
    h, w = cov.shape
    fon = np.zeros((h, w), bool) if fixed_on is None else np.asarray(fixed_on, bool)
    foff = np.zeros((h, w), bool) if fixed_off is None else np.asarray(fixed_off, bool)
    fixed = (fon | foff).tolist()
    rows = cov.tolist()
    out = np.zeros((h, w), bool)
    nxt = [0.0] * (w + 2)
    for y in range(h):
        cur, nxt = nxt, [0.0] * (w + 2)
        row, fx, o = rows[y], fixed[y], [False] * w
        if y % 2 == 0:
            xs, step = range(w), 1
        else:
            xs, step = range(w - 1, -1, -1), -1
        for x in xs:
            if fx[x]:
                continue
            v = row[x] + cur[x + 1]
            if v >= 0.5:
                o[x] = True
                e = v - 1.0
            else:
                e = v
            cur[x + 1 + step] += e * 7 / 16
            nxt[x + 1 - step] += e * 3 / 16
            nxt[x + 1] += e * 5 / 16
            nxt[x + 1 + step] += e * 1 / 16
        out[y] = o
    return out | fon
