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
``sigma`` = pooled standard deviation of repeats of the same level
(``sqrt(mean_g var_g)``). It includes material variation (grain, local focus),
which is the noise that matters for an engraving. The plateau tolerance is::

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

7. Physical model (diagnostic)
------------------------------
With ``u = 1 - g/255`` the commanded power fraction, and laser output
rising linearly above threshold::

    D(u) = 1 - exp(-(max(0, u - u_th) / u0)^k)     burn fraction
    Y(u) = Yw (1 - B D(u))                          relative luminance
    L(u) = L*(Y(u))

``u_th`` is the firing threshold (as a fraction of the job power), ``u0`` the
characteristic excess drive, ``k`` the steepness and ``B`` the burn depth
(negative for lightening materials). The fit is nonlinear least squares,
multi-started over ``u_th``. Comparing ``u0 * power`` across speeds tests
whether burns depend only on energy density.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from . import color

G_DENSE = np.linspace(0, 255, 255 * 8 + 1)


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


def parametric_model(g, Yw, B, u_th, u0, k):
    u = 1.0 - np.asarray(g, float) / 255.0
    x = np.clip(u - u_th, 0.0, None) / u0
    D = 1.0 - np.exp(-np.power(x, k))
    return color.y_to_lstar(np.clip(Yw * (1.0 - B * D), 1e-6, None))


def fit_parametric(g: np.ndarray, L: np.ndarray, w: np.ndarray) -> dict | None:
    """Threshold-linear + Weibull burn model (see module docstring, section 7)."""
    Ywh = color.lstar_to_y(L[np.argmax(g)])
    Yd = color.lstar_to_y(L[np.argmin(g)])
    B0 = 1.0 - Yd / max(Ywh, 1e-6)
    B0 = B0 if abs(B0) > 1e-3 else 0.5
    sw = np.sqrt(w)
    lo, hi = np.array([0.5, -10.0, 0.0, 1e-3, 0.3]), np.array([1.5, 0.999, 0.99, 50.0, 10.0])

    def resid(p):
        return sw * (parametric_model(g, *p) - L)

    best = None
    for u_th0 in (0.0, 0.1, 0.25, 0.4, 0.6, 0.8):
        for u00 in (0.1, 0.5):
            x0 = np.clip([Ywh, B0, u_th0, u00, 1.5], lo + 1e-6, hi - 1e-6)
            try:
                r = least_squares(resid, x0, bounds=(lo, hi), max_nfev=500)
            except ValueError:
                continue
            cost = float(np.sum(r.fun**2))
            if best is None or cost < best[0]:
                best = (cost, r.x)
    if best is None:
        return None
    Yw, B, u_th, u0, k = best[1]
    pred = parametric_model(g, Yw, B, u_th, u0, k)
    return {
        "Yw": float(Yw), "B": float(B), "u_th": float(u_th), "u0": float(u0), "k": float(k),
        "g_threshold": float(255 * (1 - u_th)),
        "rmse": float(np.sqrt(np.average((pred - L) ** 2, weights=w))),
    }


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
    parametric: dict | None
    warnings: list[str] = field(default_factory=list)

    def forward(self, g) -> np.ndarray:
        """Smooth monotone f(g) in L* units."""
        g = np.clip(np.asarray(g, float), 0, 255)
        if len(self.knots_g) == 1:
            return np.full_like(g, self.knots_L[0])
        z = PchipInterpolator(self.knots_g, self.direction * self.knots_L, extrapolate=False)(
            np.clip(g, self.knots_g[0], self.knots_g[-1])
        )
        return self.direction * z

    def inverse(self, L) -> np.ndarray:
        """g = f^{-1}(L) within the usable range (L clipped to [L_min, L_max])."""
        return inverse_from_curve(G_DENSE, self.forward(G_DENSE), self.direction, self.g_lo, self.g_hi,
                                  np.clip(L, self.L_min, self.L_max))

    @property
    def dL(self) -> float:
        return self.L_max - self.L_min


def inverse_from_curve(g, L, direction, g_lo, g_hi, L_target) -> np.ndarray:
    """Invert a sampled monotone curve on [g_lo, g_hi] by linear interpolation."""
    m = (g >= g_lo - 1e-9) & (g <= g_hi + 1e-9)
    gs, zs = g[m], direction * L[m]
    zs = np.maximum.accumulate(zs) + np.arange(len(zs)) * 1e-9  # strictly increasing
    return np.interp(direction * np.asarray(L_target, float), zs, gs)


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
    sigma = float(np.sqrt(var.mean())) if var.size else 0.5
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

    # Knots.
    kg, kz = [], []
    for j, (a, b, v, w) in enumerate(blocks):
        if j in (0, len(blocks) - 1):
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
    g_hi = float(levels[last[0]])
    saturation = (float(levels[0]), g_lo) if first[1] - first[0] > 1 else None
    dead_zone = (g_hi, float(levels[-1])) if last[1] - last[0] > 1 else None
    if len(blocks) == 1:
        g_lo, g_hi = float(levels[0]), float(levels[-1])

    fit = CurveFit(
        coupon=coupon, settings=dict(settings or {}), direction=s, levels=levels, L_mean=mean, L_sd=sd, n=n,
        patch_g=g, patch_L=L, sigma=sigma, tol=float(tol), iso=iso, knots_g=kg, knots_L=s * kz,
        g_lo=g_lo, g_hi=g_hi, saturation=saturation, dead_zone=dead_zone, L_min=0.0, L_max=0.0,
        clipped={}, lut=np.zeros(256), rmse=0.0, max_resid=0.0, parametric=None, warnings=warnings,
    )

    L_lo, L_hi = float(fit.forward(g_lo)), float(fit.forward(g_hi))
    fit.L_min, fit.L_max = min(L_lo, L_hi), max(L_lo, L_hi)
    L_unburned = L_hi  # g_hi side is always the no-burn side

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
    if abs(L_unburned - (fit.L_max if s > 0 else fit.L_min)) < 1e-9:
        lut[unburned_end] = 255.0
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

    steps = np.abs(np.diff(mean))
    j = int(np.argmax(steps))
    if steps[j] > 15.0:
        warnings.append(
            f"lightness jumps {steps[j]:.0f} L* between g = {levels[j]:.0f} and {levels[j + 1]:.0f}: "
            "the curve is poorly sampled there; use more --levels or less power"
        )

    fit.parametric = fit_parametric(g, L, np.ones_like(g))
    return fit


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------


def _num(v):
    try:
        return float(v) if v not in ("", None) else None
    except ValueError:
        return None


def read_measurements(path: Path) -> dict[int, dict]:
    """Per-patch CSV from ``lasercal measure`` -> {coupon: {settings, g, L}}."""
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
                },
            )
            L = _num(row.get("L"))
            if L is None:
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
