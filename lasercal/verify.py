"""Check a profile on real material: engrave a corrected step wedge, measure it,
and confirm the tones come out evenly spaced.

Make
----
Choose ``N`` desired tones ``t_i = i / (N-1)``. Each targets
``L_i = L_min + t_i (L_max - L_min)`` from the profile, and is sent as the
*fractional* gray ``g_i = f^{-1}(L_i)`` (exactly what ``apply`` would produce).
A patch cannot hold a fractional gray, so each one is TPDF-dithered between
the two neighbouring integers. Its area average is ``g_i`` in expectation,
just as in an ``apply``-ed photo. The coupon reuses the calibration geometry
(markers, QR, label "VERIFY"), with marker IDs offset (default coupon index
60) so it cannot be confused with a sweep coupon in the same photo. The full
profile is embedded in the layout, so the check needs nothing else.

Check
-----
Measure with the normal pipeline, then for each step compare the mean
measured ``Lbar_i`` with ``L_i``::

    dev_i  = Lbar_i - L_i
    tol    = max(JND, 2 sigma)            sigma = pooled repeat SD of the wedge
    PASS   if max |dev_i| <= tol
    R^2    = 1 - sum dev^2 / sum (L_i - mean L)^2      (agreement with the target line)
    Lbar   ~ a + b L                       (least squares: offset a, slope b)

A failing check is classified as one of the following (any of them means:
recalibrate under the conditions you will engrave in):

* a uniform **offset**: lighting/exposure or a different board;
* a **slope** error: the material darkens more or less than it did at
  calibration (batch, focus, tube power drift);
* a **shape** error: the curve itself is off somewhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .apply import correct
from .target import TargetSpec, write_target

JND = 2.3
VERIFY_INDEX = 60


# --------------------------------------------------------------------------
# Make
# --------------------------------------------------------------------------


def wedge_values(profile: dict, steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(t, fractional gray g, target L*) for an N-step wedge."""
    t = np.linspace(0.0, 1.0, steps)
    _, g, L = correct(t, profile, dither=False)
    return t, np.round(g, 3), L


def make_verify_target(
    profile: dict,
    out: Path,
    steps: int = 16,
    repeats: int = 2,
    index: int = VERIFY_INDEX,
    seed: int = 0,
    px_per_mm: float | None = None,
    patch_mm: float = 4.0,
    gap_mm: float = 1.5,
    profile_path: str | None = None,
) -> dict:
    md = profile["metadata"]
    t, g, L = wedge_values(profile, steps)
    if len(np.unique(g)) != len(g):
        raise ValueError("profile's usable range is too narrow for this many steps; use fewer --steps")
    lpc = md.get("lines_per_cm")
    spec = TargetSpec(
        levels=steps, repeats=repeats, patch_mm=patch_mm, gap_mm=gap_mm, seed=seed,
        px_per_mm=px_per_mm or (lpc / 10.0 if lpc else 10.0),
        speeds_mm_s=[md.get("speed_mm_s")], powers_pct=[md.get("power_pct")], lines_per_cm=[lpc],
        values=g.tolist(), t_values=t.tolist(), first_index=index,
    )
    extra = {"verify": {"steps": steps, "t": t.tolist(), "g": g.tolist(), "L_target": np.round(L, 4).tolist(),
                        "profile_path": profile_path, "profile": profile}}
    return write_target(spec, out, extra)


# --------------------------------------------------------------------------
# Check
# --------------------------------------------------------------------------


@dataclass
class VerifyReport:
    t: np.ndarray
    g: np.ndarray
    L_target: np.ndarray
    L_mean: np.ndarray
    L_sd: np.ndarray
    n: np.ndarray
    patch_t: np.ndarray
    patch_g: np.ndarray
    patch_L: np.ndarray
    sigma: float
    tol: float
    max_abs: float
    rms: float
    r2: float
    slope: float
    offset: float
    bias: float
    passed: bool
    diagnosis: list[str] = field(default_factory=list)
    settings: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "passed": self.passed, "max_abs_dev_L": round(self.max_abs, 3), "rms_dev_L": round(self.rms, 3),
            "r2": round(self.r2, 5), "slope": round(self.slope, 4), "offset_L": round(self.offset, 3),
            "mean_bias_L": round(self.bias, 3), "tolerance_L": round(self.tol, 3), "repeat_sd_L": round(self.sigma, 3),
            "diagnosis": self.diagnosis,
        }


def analyse_wedge(patches: list[dict], layout: dict, jnd: float = JND) -> VerifyReport:
    """Compare measured patches of a verification coupon with their targets."""
    v = layout["verify"]
    ur = v["profile"]["usable_range"]
    t_of = {p["id"]: p["t"] for p in layout["block"]["patches"]}
    pt = np.array([t_of[p["patch_id"]] for p in patches], float)
    pg = np.array([p["level"] for p in patches], float)
    pL = np.array([p["L"] for p in patches], float)
    ok = np.isfinite(pL)
    pt, pg, pL = pt[ok], pg[ok], pL[ok]

    ts = np.unique(pt)
    mean = np.array([pL[pt == x].mean() for x in ts])
    sd = np.array([pL[pt == x].std(ddof=1) if (pt == x).sum() > 1 else np.nan for x in ts])
    n = np.array([(pt == x).sum() for x in ts])
    g = np.array([pg[pt == x][0] for x in ts])
    target = ur["L_min"] + ts * (ur["L_max"] - ur["L_min"])
    gap = v["profile"].get("light_gap")
    if gap:  # the unburned end of the wedge is bare material, across the light gap
        unburned_t = 1.0 if v["profile"]["direction"] == "darkens" else 0.0
        target = np.where(ts == unburned_t, gap["L_white"], target)

    var = sd[np.isfinite(sd)] ** 2
    sigma = float(np.sqrt(var.mean())) if var.size else 0.0
    tol = max(jnd, 2.0 * sigma)
    dev = mean - target
    max_abs = float(np.abs(dev).max())
    rms = float(np.sqrt(np.mean(dev**2)))
    ss = float(np.sum((target - target.mean()) ** 2))
    r2 = 1.0 - float(np.sum(dev**2)) / ss if ss > 0 else float("nan")
    b, a = np.polyfit(target, mean, 1)
    bias = float(dev.mean())
    passed = max_abs <= tol

    diag = []
    if not passed:
        resid_after_bias = np.abs(dev - bias).max()
        if abs(bias) > tol / 2 and resid_after_bias <= tol:
            diag.append(
                f"uniform offset of {bias:+.1f} L*: lighting/exposure or the board differs from calibration "
                "(re-shoot under the calibration conditions, or recalibrate)"
            )
        if abs(b - 1) > 0.05:
            what = "more" if b > 1 else "less"
            diag.append(
                f"range scaled by {b:.2f}: the material is responding {what} strongly than at calibration "
                "(batch, focus or tube drift?): recalibrate"
            )
        if not diag:
            worst = int(np.argmax(np.abs(dev)))
            diag.append(f"curve shape is off (worst at t = {ts[worst]:.2f}, {dev[worst]:+.1f} L*): "
                        "recalibrate, with more --levels")
    return VerifyReport(ts, g, target, mean, sd, n, pt, pg, pL, sigma, tol, max_abs, rms, r2, float(b), float(a),
                        bias, passed, diag, dict(layout["coupons"][0]["settings"]))
