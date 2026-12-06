"""Fit the tone transfer curve f: input gray g -> engraved lightness L*, and invert it.

Notation
--------
``g`` is the 8-bit gray sent to XCS (0 = full power, 255 = no burn).
``L`` is the measured relative lightness (unburned material = 100).
Each level is engraved ``n`` times; ``Lbar_g`` is the mean of its repeats.

1. Direction
------------
Darkening materials (wood, leather) have L increasing with g; lightening
ones (slate, anodised aluminium, dark stone) have L decreasing with g.
``s = sign(corr(g, L))`` and we work with ``z = s L``, which is non-decreasing
in g for every material. All shape constraints below are stated for ``z``.

2. Noise scale
--------------
``sigma`` is the patch-to-patch scatter. It includes material variation
(grain, local focus), which is the noise that matters for an engraving.

* With repeats (4 or more levels engraved more than once): the pooled standard
  deviation of repeats, ``sqrt(mean_g var_g)``.
* Without (the default sheet engraves each level once): from how far each
  level's value departs from the straight line through its two neighbours.
  For levels ``g_a < g_i < g_b`` with weights ``w_a = (g_b - g_i)/(g_b - g_a)``
  and ``w_b = 1 - w_a``, the residual ``r_i = L_i - (w_a L_a + w_b L_b)`` of
  pure noise has variance ``sigma^2 (1 + w_a^2 + w_b^2)``, so::

      sigma = 1.4826 * median |r_i / sqrt(1 + w_a^2 + w_b^2)|

  The median ignores the few residuals where the curve truly bends sharply
  (e.g. the cliff next to white); on a smooth curve it slightly overestimates
  the noise, which errs on the side of counting fewer tones.

The plateau tolerance is::

    tol = max(0.5, 2.5 sigma / sqrt(n_rep))      [L* units]

3. Isotonic regression (pool adjacent violators)
------------------------------------------------
Solve  ``min sum_g n_g (zhat_g - zbar_g)^2  s.t.  zhat non-decreasing``.
PAV merges adjacent violating levels into blocks whose value is their weighted
mean; the result is the exact L2 projection onto monotone sequences.

4. Plateaus
-----------
* **Dead zone** (high g): commanded power below the tube's firing threshold,
  so nothing burns. These are the blocks at the high-g end whose value is
  within ``tol`` of the top block. They are merged into one flat block.
* **Saturation** (low g): the burn has stopped getting darker. These are the
  blocks at the low-g end within ``tol`` of the bottom block, also merged.

5. Smooth monotone interpolant
------------------------------
Knots: the two plateau blocks contribute both ends of their g-extent (so they
stay exactly flat); interior blocks contribute one knot at their weighted mean
g. A PCHIP (Fritsch-Carlson) interpolant through strictly increasing knots
is monotone and C1, with no overshoot.

6. Usable range and inverse
---------------------------
``[g_lo, g_hi]`` runs from the end of saturation to the start of the dead
zone. ``L_min, L_max`` are the curve's values there, optionally tightened by
``--clip-dark`` / ``--clip-light``. The inverse is taken by interpolating the
dense forward curve restricted to ``[g_lo, g_hi]``, where it is strictly
monotone, so flat stretches can never be selected.

The LUT maps *desired normalised lightness* ``t = i/255`` to the XCS gray
``g = f^{-1}(L_min + t (L_max - L_min))``. The unburned endpoint (pure image
white for wood) maps to exactly g = 255, not to the threshold edge, so the
tube never fires erratically in highlights.

7. Distinguishable tones
------------------------
One number for "how much dynamic range does this setting give": the usable
range divided by the smallest step that is both visible and real::

    step  = max(JND, 2 sigma)        JND = 2.3 L* (just-noticeable difference)
    tones = 1 + (L_max - L_min) / step

On grainy material the repeat noise ``sigma`` sets the step, so tones the
material cannot hold reliably are not counted. If there is a light gap (section
8), bare material counts as one more tone.

8. The light gap
----------------
Real XCS burns showed that every non-white gray burns at least a little, and
burning stops abruptly a few grays below white. So the last step into the
unburned plateau can be a *jump*: from the lightest burn ``L_floor`` (at gray
``g_floor``) straight to bare material (at ``g_white``). Levels within
``max(2, 2 sigma)`` of bare material count as unburned; if the step from the
level below them exceeds ``max(12, 4 sigma)`` L*, the profile treats the tones
in between as *unmeasured*:

* the smooth curve stops at ``g_floor``; above it the forward curve holds
  ``L_floor`` until ``g_white``, then bare material;
* the usable range ends at ``L_floor``, so ``apply`` never targets the gap;
* pure white still maps to gray 255 (left bare).

With coarse levels a steep slope can look like a jump, so the warning suggests
measuring grays between ``g_floor`` and ``g_white`` to check.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


G_DENSE = np.linspace(0, 255, 255 * 8 + 1)
GAP_MIN_L = 12.0  # smallest final step into white treated as a light gap (section 8)
JND = 2.3  # just-noticeable difference in L*


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------


def pav(y: np.ndarray, w: np.ndarray) -> list[tuple[int, int, float, float]]:
    """Weighted pool-adjacent-violators for a non-decreasing fit.

    Returns blocks ``(start, stop, value, weight)`` over indices ``[start, stop)``.
    """
    blocks: list[list] = []
    for i, (yi, wi) in enumerate(zip(y, w)):
        blocks.append([i, i + 1, float(yi), float(wi)])
        while len(blocks) > 1 and blocks[-2][2] > blocks[-1][2]:
            b = blocks.pop()
            a = blocks[-1]
            a[2] = (a[2] * a[3] + b[2] * b[3]) / (a[3] + b[3])
            a[3] += b[3]
            a[1] = b[1]
    return [tuple(b) for b in blocks]


def _merge(blocks, idx):
    """Merge a contiguous run of blocks (by list index) into one."""
    sel = [blocks[i] for i in idx]
    w = sum(b[3] for b in sel)
    v = sum(b[2] * b[3] for b in sel) / w
    return (sel[0][0], sel[-1][1], v, w)


# --------------------------------------------------------------------------
# The fit
# --------------------------------------------------------------------------


@dataclass
class CurveFit:
    coupon: int | None
    settings: dict
    direction: int  # +1 darkens (L rises with g), -1 lightens
    levels: np.ndarray
    L_mean: np.ndarray
    L_sd: np.ndarray
    n: np.ndarray
    patch_g: np.ndarray
    patch_L: np.ndarray
    sigma: float
    tol: float
    iso: np.ndarray  # isotonic fit at each level (in L units)
    knots_g: np.ndarray
    knots_L: np.ndarray
    g_lo: float
    g_hi: float
    saturation: tuple[float, float] | None
    dead_zone: tuple[float, float] | None
    L_min: float
    L_max: float
    clipped: dict
    lut: np.ndarray
    rmse: float
    max_resid: float
    warnings: list[str] = field(default_factory=list)
    light_gap: dict | None = None  # {g_floor, L_floor, g_white, L_white}, see section 8

    def forward(self, g) -> np.ndarray:
        """Smooth monotone f(g) in L* units (a step to bare material across a light gap)."""
        g = np.clip(np.asarray(g, float), 0, 255)
        if len(self.knots_g) == 1:
            out = np.full_like(g, self.knots_L[0])
        else:
            z = PchipInterpolator(self.knots_g, self.direction * self.knots_L, extrapolate=False)(
                np.clip(g, self.knots_g[0], self.knots_g[-1])
            )
            out = self.direction * z
        if self.light_gap:
            gap = self.light_gap
            out = np.where(g >= gap["g_white"], gap["L_white"], np.where(g > gap["g_floor"], gap["L_floor"], out))
        return out

    def inverse(self, L) -> np.ndarray:
        """g = f^{-1}(L) within the usable range (L clipped to [L_min, L_max])."""
        return inverse_from_curve(G_DENSE, self.forward(G_DENSE), self.direction, self.g_lo, self.g_hi,
                                  np.clip(L, self.L_min, self.L_max))

    @property
    def dL(self) -> float:
        return self.L_max - self.L_min

    def tones(self, jnd: float = JND) -> float:
        """Distinguishable tones in the usable range (module docstring, section 7)."""
        return 1.0 + self.dL / max(jnd, 2.0 * self.sigma) + (1.0 if self.light_gap else 0.0)


def inverse_from_curve(g, L, direction, g_lo, g_hi, L_target) -> np.ndarray:
    """Invert a sampled monotone curve on [g_lo, g_hi] by linear interpolation."""
    m = (g >= g_lo - 1e-9) & (g <= g_hi + 1e-9)
    gs, zs = g[m], direction * L[m]
    zs = np.maximum.accumulate(zs) + np.arange(len(zs)) * 1e-9  # strictly increasing
    return np.interp(direction * np.asarray(L_target, float), zs, gs)


def neighbour_noise(levels: np.ndarray, L: np.ndarray) -> float:
    """Noise estimate without repeats (module docstring, section 2)."""
    g = np.asarray(levels, float)
    L = np.asarray(L, float)
    if len(g) < 5:
        return 0.5
    ga, gi, gb = g[:-2], g[1:-1], g[2:]
    wa = (gb - gi) / (gb - ga)
    wb = 1.0 - wa
    r = (L[1:-1] - (wa * L[:-2] + wb * L[2:])) / np.sqrt(1.0 + wa**2 + wb**2)
    return float(1.4826 * np.median(np.abs(r)))


def aggregate(g: np.ndarray, L: np.ndarray):
    levels = np.unique(g)
    mean = np.array([L[g == v].mean() for v in levels])
    sd = np.array([L[g == v].std(ddof=1) if (g == v).sum() > 1 else np.nan for v in levels])
    n = np.array([(g == v).sum() for v in levels])
    return levels, mean, sd, n


def fit_curve(
    g,
    L,
    settings: dict | None = None,
    coupon: int | None = None,
    *,
    tol: float | None = None,
    clip_dark: float | None = None,
    clip_light: float | None = None,
) -> CurveFit:
    """Fit one coupon's measurements (per-patch arrays ``g``, ``L``)."""
    g = np.asarray(g, float)
    L = np.asarray(L, float)
    ok = np.isfinite(g) & np.isfinite(L)
    g, L = g[ok], L[ok]
    if len(np.unique(g)) < 4:
        raise ValueError("need at least 4 distinct gray levels to fit a curve")
    warnings: list[str] = []

    levels, mean, sd, n = aggregate(g, L)
    s = 1 if np.corrcoef(g, L)[0, 1] >= 0 else -1
    var = sd[np.isfinite(sd)] ** 2
    sigma = float(np.sqrt(var.mean())) if var.size >= 4 else neighbour_noise(levels, mean)
    sigma = max(sigma, 0.1)
    n_rep = float(np.median(n))
    if tol is None:
        tol = max(0.5, 2.5 * sigma / np.sqrt(n_rep))

    z = s * mean
    blocks = pav(z, n.astype(float))

    # Plateaus: merge end blocks within tol of the extreme block.
    top = blocks[-1][2]
    i_top = len(blocks) - 1
    while i_top > 0 and top - blocks[i_top - 1][2] <= tol:
        i_top -= 1
    blocks = blocks[:i_top] + [_merge(blocks, range(i_top, len(blocks)))]
    bot = blocks[0][2]
    i_bot = 0
    while i_bot < len(blocks) - 2 and blocks[i_bot + 1][2] - bot <= tol:
        i_bot += 1
    blocks = [_merge(blocks, range(0, i_bot + 1))] + blocks[i_bot + 1 :]

    iso = np.empty(len(levels))
    for a, b, v, _ in blocks:
        iso[a:b] = s * v

    # Light gap (section 8): a jump from the last burned block to the unburned plateau.
    # Blocks within max(2, 2 sigma) of the top count as unburned (noise can split
    # that plateau); the jump is measured from the block just below them.
    light_gap = None
    top = blocks[-1][2]
    k = len(blocks) - 1
    while k > 0 and blocks[k - 1][2] >= top - max(2.0, 2 * sigma):
        k -= 1
    if k >= 1 and top - blocks[k - 1][2] > max(GAP_MIN_L, 4 * sigma):
        blocks = blocks[:k] + [_merge(blocks, range(k, len(blocks)))]
        white, floor = blocks[-1], blocks[-2]
        light_gap = {
            "g_floor": float(levels[white[0] - 1]), "L_floor": float(s * floor[2]),
            "g_white": float(levels[white[0]]), "L_white": float(s * white[2]),
        }
    curve_blocks = blocks[:-1] if light_gap else blocks
    for a, b, v, _ in blocks:
        iso[a:b] = s * v

    # Knots.
    kg, kz = [], []
    for j, (a, b, v, w) in enumerate(curve_blocks):
        if j in (0, len(curve_blocks) - 1):
            pts = [levels[a], levels[b - 1]] if b - a > 1 else [levels[a]]
        else:
            pts = [float(np.average(levels[a:b], weights=n[a:b]))]
        for p in pts:
            if not kg or p > kg[-1]:
                kg.append(float(p))
                kz.append(v)
    kg, kz = np.array(kg), np.array(kz)

    # Zones.
    first, last = blocks[0], blocks[-1]
    g_lo = float(levels[first[1] - 1])
    g_hi = light_gap["g_floor"] if light_gap else float(levels[last[0]])
    saturation = (float(levels[0]), g_lo) if first[1] - first[0] > 1 else None
    dead_zone = (g_hi, float(levels[-1])) if last[1] - last[0] > 1 else None
    if len(blocks) == 1:
        g_lo, g_hi = float(levels[0]), float(levels[-1])

    fit = CurveFit(
        coupon=coupon, settings=dict(settings or {}), direction=s, levels=levels, L_mean=mean, L_sd=sd, n=n,
        patch_g=g, patch_L=L, sigma=sigma, tol=float(tol), iso=iso, knots_g=kg, knots_L=s * kz,
        g_lo=g_lo, g_hi=g_hi, saturation=saturation, dead_zone=dead_zone, L_min=0.0, L_max=0.0,
        clipped={}, lut=np.zeros(256), rmse=0.0, max_resid=0.0, warnings=warnings, light_gap=light_gap,
    )

    L_lo, L_hi = float(fit.forward(g_lo)), float(fit.forward(g_hi))
    fit.L_min, fit.L_max = min(L_lo, L_hi), max(L_lo, L_hi)
    L_unburned = light_gap["L_white"] if light_gap else L_hi  # the g_hi side is the no-burn side

    if clip_dark is not None and clip_dark > fit.L_min:
        fit.clipped["dark"] = float(clip_dark)
        fit.L_min = min(float(clip_dark), fit.L_max)
    if clip_light is not None and clip_light < fit.L_max:
        fit.clipped["light"] = float(clip_light)
        fit.L_max = max(float(clip_light), fit.L_min)
    # Narrow the g range to the clipped L range.
    ga, gb = sorted(fit.inverse([fit.L_min, fit.L_max]).tolist())
    fit.g_lo, fit.g_hi = float(ga), float(gb)

    if fit.dL < max(2.0, 2 * tol):
        warnings.append(
            f"usable range is only {fit.dL:.1f} L*: the laser barely marks the material at these settings"
        )

    # LUT: desired normalised lightness -> XCS gray.
    t = np.arange(256) / 255.0
    lut = fit.inverse(fit.L_min + t * (fit.L_max - fit.L_min))
    unburned_end = 255 if s > 0 else 0
    if light_gap or abs(L_unburned - (fit.L_max if s > 0 else fit.L_min)) < 1e-9:
        lut[unburned_end] = 255.0  # pure white (or slate's darkest) stays bare
    fit.lut = lut

    pred = fit.forward(levels)
    resid = mean - pred
    fit.rmse = float(np.sqrt(np.average(resid**2, weights=n)))
    fit.max_resid = float(np.abs(resid).max())
    if fit.max_resid > 4 * max(sigma, 0.5):
        warnings.append(f"largest level residual {fit.max_resid:.1f} L*: check the debug overlay for bad patches")
    viol = np.where(s * np.diff(mean) < -max(3 * sigma, 1.5))[0]
    if viol.size:
        warnings.append(
            "non-monotone response near g = "
            + ", ".join(str(int(levels[i])) for i in viol[:5])
            + " (glossy char reading light?): consider --clip-dark"
        )

    if light_gap:
        warnings.append(
            f"no measured tones between L* {light_gap['L_floor']:.0f} (gray {light_gap['g_floor']:.0f}) and bare "
            f"material (gray {light_gap['g_white']:.0f}): highlights will be one or the other. To check whether "
            f"that's a true jump, measure grays between {light_gap['g_floor']:.0f} and {light_gap['g_white']:.0f}"
        )
    steps = np.abs(np.diff(mean))
    if light_gap:
        steps[np.searchsorted(levels, light_gap["g_floor"])] = 0.0  # already reported as the gap
    j = int(np.argmax(steps))
    if steps[j] > 20.0:  # a genuine jump, not just a steep stretch between levels
        warnings.append(
            f"lightness jumps {steps[j]:.0f} L* between g = {levels[j]:.0f} and {levels[j + 1]:.0f}: "
            "the curve is poorly sampled there; use more --levels or less power"
        )

    return fit


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------


def _num(v):
    try:
        return float(v) if v not in ("", None) else None
    except ValueError:
        return None


def fit_ladder(rows) -> dict | None:
    """Dither ladder from measured patches: ``rows`` = [(gray, coverage, L)].

    Needs the all-bare patch (coverage 0) and at least two coverages of one dot
    gray. With several dot grays (a dither test sheet), the lightest is used.
    Repeats are averaged, then the curve is made monotone (more dots never
    lighter) by pool-adjacent-violators. Returns None if there is no ladder.
    """
    rows = [(float(g), float(c), float(L)) for g, c, L in rows if np.isfinite(L)]
    bare = [L for g, c, L in rows if c == 0]
    dots = sorted({g for g, c, L in rows if c > 0})
    if not bare or not dots:
        return None
    dot = dots[-1]
    covs = sorted({c for g, c, L in rows if g == dot and c > 0})
    if len(covs) < 2:
        return None
    cov = np.array([0.0] + covs)
    Lm = np.array([np.mean(bare)] + [np.mean([L for g, c, L in rows if g == dot and c == cc]) for cc in covs])
    n = np.array([len(bare)] + [sum(1 for g, c, _ in rows if g == dot and c == cc) for cc in covs], float)
    iso = np.empty_like(Lm)
    for a, b, v, _ in pav(-Lm, n):  # PAV fits non-decreasing: run it on -L
        iso[a:b] = -v
    return {
        "dot_gray": int(dot) if dot.is_integer() else dot,
        "coverage": [round(float(c), 4) for c in cov],
        "L": [round(float(v), 3) for v in iso],
        "L_measured": [round(float(v), 3) for v in Lm],
        "n": [int(v) for v in n],
    }


def ladder_coverage(ladder: dict, L) -> np.ndarray:
    """Dot coverage that gives lightness L, by linear interpolation of the ladder."""
    cov = np.asarray(ladder["coverage"], float)[::-1]  # L rises as coverage falls
    Ls = np.asarray(ladder["L"], float)[::-1]
    return np.interp(np.asarray(L, float), Ls, cov)


def read_measurements(path: Path) -> dict[int, dict]:
    """Per-patch CSV from ``lasercal measure`` -> {coupon: {settings, g, L, ladder}}.

    ``g``/``L`` are the flat gray levels (the tone curve); ``ladder`` holds the
    dither patches as (gray, coverage, L)."""
    out: dict[int, dict] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            k = int(row.get("coupon") or 0)
            d = out.setdefault(
                k,
                {
                    "settings": {
                        "speed_mm_s": _num(row.get("speed_mm_s")),
                        "power_pct": _num(row.get("power_pct")),
                        "lines_per_cm": _num(row.get("lines_per_cm")),
                    },
                    "g": [],
                    "L": [],
                    "ladder": [],
                },
            )
            L = _num(row.get("L"))
            if L is None:
                continue
            if row.get("coverage"):  # dither patches aren't tone-curve data
                d["ladder"].append((float(row["level"]), float(row["coverage"]), L))
                continue
            d["g"].append(float(row["level"]))
            d["L"].append(L)
    return out


def read_measure_summary(meas_csv: Path) -> dict | None:
    p = Path(meas_csv).with_suffix(".json")
    if p.exists():
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            return None
    return None
