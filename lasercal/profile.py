"""Profile files: one material x settings calibration, as JSON.

A profile is self-contained: ``apply`` needs nothing else. It stores the
measured data (so it can be re-fit or audited), the smooth forward curve at
every integer gray level, the usable range, and a 256-entry LUT.

Schema (``schema_version`` 1)::

    {
      "schema_version": 1,
      "metadata": {machine, software, mode, material, power_pct, speed_mm_s,
                   lines_per_cm, passes, focus, capture, date, notes,
                   coupon, layout_hash, source},
      "direction": "darkens" | "lightens",
      "measurements": [{"level", "L", "L_sd", "n"}],
      "forward_curve": {"g": [0..255], "L": [...]},
      "knots": {"g": [...], "L": [...]},
      "zones": {"saturation_g": [a, b] | null, "dead_zone_g": [a, b] | null},
      "light_gap": {"g_floor", "L_floor", "g_white", "L_white"} | null,
      "dither_ladder": {"dot_gray", "coverage", "L", "L_measured", "n"} | null,
      "usable_range": {"L_min", "L_max", "g_min", "g_max", "dL", "clipped"},
      "noise": {"repeat_sd_L", "plateau_tol_L"},
      "fit_quality": {"rmse_L", "max_abs_resid_L", "tones"},
      "lut": {"description": "...", "values": [256 floats]},
      "warnings": [...]
    }
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

import numpy as np

from .fit import CurveFit, inverse_from_curve

SCHEMA_VERSION = 1
LUT_DESCRIPTION = (
    "index i = desired normalised lightness t = i/255 (0 = darkest tone the material can make, "
    "1 = lightest); value = XCS input gray (float, 0..255) that produces it"
)

DEFAULT_METADATA = {
    "machine": "xTool P2 (original), 55 W CO2",
    "software": "xTool Creative Space",
    "mode": "grayscale",
    "material": None,
    "power_pct": None,
    "speed_mm_s": None,
    "lines_per_cm": None,
    "passes": 1,
    "focus": None,
    "capture": None,
    "date": None,
    "notes": None,
}


def _r(x, nd=4):
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_r(v, nd) for v in x]
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


def profile_from_fit(fit: CurveFit, metadata: dict | None = None, ladder: dict | None = None) -> dict:
    """Profile dict from a tone-curve fit, plus the dither ladder if the sheet had one.

    The ladder is only kept when the curve has a light gap (that's what it's for);
    ``apply`` then renders tones inside the gap as dots of ``dot_gray`` on bare
    material."""
    md = dict(DEFAULT_METADATA)
    md.update({k: v for k, v in fit.settings.items() if v is not None})
    md.update({k: v for k, v in (metadata or {}).items() if v is not None})
    md.setdefault("coupon", fit.coupon)
    md["date"] = md.get("date") or _dt.date.today().isoformat()
    g = np.arange(256)
    use_ladder = bool(ladder and fit.light_gap and fit.direction > 0)
    # With a ladder the gap is bridged, so the "one or the other" warning no longer applies.
    warnings = [w for w in fit.warnings if not (use_ladder and w.startswith("no measured tones between"))]
    return {
        "schema_version": SCHEMA_VERSION,
        "metadata": md,
        "direction": "darkens" if fit.direction > 0 else "lightens",
        "measurements": [
            {"level": int(lv), "L": _r(m), "L_sd": _r(s), "n": int(n)}
            for lv, m, s, n in zip(fit.levels, fit.L_mean, fit.L_sd, fit.n)
        ],
        "forward_curve": {"g": g.tolist(), "L": _r(fit.forward(g))},
        "knots": {"g": _r(fit.knots_g), "L": _r(fit.knots_L)},
        "zones": {
            "saturation_g": _r(fit.saturation) if fit.saturation else None,
            "dead_zone_g": _r(fit.dead_zone) if fit.dead_zone else None,
        },
        "light_gap": {k: _r(v) for k, v in fit.light_gap.items()} if fit.light_gap else None,
        "dither_ladder": ladder if use_ladder else None,
        "usable_range": {
            "L_min": _r(fit.L_min), "L_max": _r(fit.L_max),
            "g_min": _r(fit.g_lo), "g_max": _r(fit.g_hi),
            "dL": _r(fit.dL), "clipped": fit.clipped,
        },
        "noise": {"repeat_sd_L": _r(fit.sigma), "plateau_tol_L": _r(fit.tol)},
        "fit_quality": {
            "rmse_L": _r(fit.rmse),
            "max_abs_resid_L": _r(fit.max_resid),
            "tones": _r(fit.tones(), 2),
        },
        "lut": {"description": LUT_DESCRIPTION, "values": _r(fit.lut, 3)},
        "warnings": warnings + _ladder_warnings(fit, ladder),
    }


def _ladder_warnings(fit: CurveFit, ladder: dict | None) -> list[str]:
    if not ladder or not fit.light_gap or fit.direction < 0:
        return []
    L_dark, L_floor = min(ladder["L"]), fit.light_gap["L_floor"]
    tol = max(2.0, 2 * fit.sigma)
    if L_dark > L_floor + tol:
        return [f"the dither ladder only reaches L* {L_dark:.0f}, lighter than the curve's light end "
                f"(L* {L_floor:.0f}): tones in between can't be made exactly; try a darker dot gray"]
    return []


def save_profile(profile: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=1))


def validate_profile(p: dict) -> None:
    """Raise ValueError if ``p`` is not a usable profile."""
    if p.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported profile schema_version {p.get('schema_version')!r}")
    for key in ("metadata", "direction", "forward_curve", "usable_range", "lut"):
        if key not in p:
            raise ValueError(f"profile is missing {key!r}")
    fc = p["forward_curve"]
    if len(fc["g"]) != len(fc["L"]) or len(fc["g"]) < 2:
        raise ValueError("forward_curve g and L must be equal-length arrays")
    if len(p["lut"]["values"]) != 256:
        raise ValueError("lut must have 256 values")
    if p["direction"] not in ("darkens", "lightens"):
        raise ValueError("direction must be 'darkens' or 'lightens'")


def load_profile(path: Path) -> dict:
    p = json.loads(Path(path).read_text())
    validate_profile(p)
    return p


def profile_inverse(p: dict, L_target) -> np.ndarray:
    """g = f^{-1}(L) from a loaded profile, within its usable range (float)."""
    s = 1 if p["direction"] == "darkens" else -1
    g = np.asarray(p["forward_curve"]["g"], float)
    L = np.asarray(p["forward_curve"]["L"], float)
    ur = p["usable_range"]
    gd = np.linspace(0, 255, 255 * 8 + 1)
    Ld = np.interp(gd, g, L)  # piecewise-linear between integer samples of a smooth curve
    Lt = np.clip(np.asarray(L_target, float), ur["L_min"], ur["L_max"])
    return inverse_from_curve(gd, Ld, s, ur["g_min"], ur["g_max"], Lt)
