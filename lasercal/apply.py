"""Pre-correct an image so it engraves with the intended tones.

Steps (order matters because the correction is nonlinear)
---------------------------------------------------------
1. **Load.** Apply EXIF orientation. Transparent pixels are composited onto
   white, meaning "don't burn".
2. **Luminance.** Decode sRGB to linear light and take ``Y`` (the CIE
   luminance, i.e. the quantity CIELAB L* is computed from). For colour
   images this is the colorimetrically correct gray, not a channel average.
3. **Resize first**, to the exact physical size at ``px_per_mm``, with Lanczos
   *in linear light* (``Y``). Averaging must happen in light: resizing after the
   correction would average gray codes on a nonlinear curve and shift tones.
   The default ``px_per_mm`` is lines/cm / 10, so one pixel row is one scan
   line and XCS has no reason to resample.
4. **Tone mapping.** ``L_in = L*(Y)`` in 0..100. Optional levels and gamma::

       t = clip((L_in - black) / (white - black), 0, 1) ** gamma

   then map linearly into the material's usable range, which keeps the
   result perceptually uniform::

       L_target = L_min + (L_max - L_min) t

5. **Invert.** ``g = f^{-1}(L_target)`` in floating point, using the profile's
   forward curve. Image white (t = 1 for wood) maps to exactly g = 255.
6. **TPDF dither, then quantise.** Add ``d = u1 + u2 - 1``, with u1, u2 uniform
   on [0, 1) (two +/-0.5 LSB rectangular dithers, so triangular on (-1, 1)
   LSB). This makes the quantisation error independent of the signal: no
   banding, even when the usable gray range is only ~100 codes wide. Pixels
   exactly at the unburned endpoint are left undithered so highlights stay
   clean. Seeded, so it is reproducible.
7. **Save** an 8-bit grayscale PNG with DPI metadata. In XCS, set the size in
   mm explicitly, because DPI handling there is unverified.

Bridging the light gap
----------------------
If the profile has a light gap *and* a dither ladder (a calibration sheet made
with ``target --dither-ladder``), the tone range runs all the way to bare
material: ``L_target = L_min + (L_bare - L_min) t``. Tones up to the curve's
light end are made with power, as above. Lighter tones become dots of the
ladder's gray on bare material: the ladder gives the dot coverage for each
target L*, and serpentine Floyd-Steinberg error diffusion (the same pattern
as on the calibration patches) places the dots. Pure white stays bare. This
only works at one pixel per scan line, so the image must not be scaled in XCS.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import color
from .dither import error_diffusion
from .fit import ladder_coverage
from .profile import load_profile, profile_inverse


@dataclass
class ToneOptions:
    black: float = 0.0  # input L* that maps to the darkest tone
    white: float = 100.0  # input L* that maps to the lightest tone
    gamma: float = 1.0  # >1 darkens midtones, <1 lightens them
    auto_levels: bool = False  # set black/white to the 0.5 / 99.5 percentiles


def load_luminance(path: str | Path) -> np.ndarray:
    """Image -> linear luminance Y in [0, 1] (float32), EXIF-rotated, alpha on white."""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):
        a = np.asarray(im, dtype=np.float64)
        a = a / (65535.0 if a.max() > 255 else 255.0)
        return color.srgb_to_linear(np.clip(a, 0, 1)).astype(np.float32)
    if im.mode == "F":
        return color.srgb_to_linear(np.clip(np.asarray(im, np.float64), 0, 1)).astype(np.float32)
    has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
    im = im.convert("RGBA" if has_alpha else "RGB")
    a = np.asarray(im, dtype=np.float64) / 255.0
    lin = color.srgb_to_linear(a[..., :3])
    Y = lin @ color.M_RGB_TO_XYZ[1]
    if has_alpha:
        alpha = a[..., 3]
        Y = alpha * Y + (1 - alpha) * 1.0  # composite on white (linear light)
    return Y.astype(np.float32)


def output_size_px(shape, px_per_mm: float, width_mm: float | None, height_mm: float | None):
    """(width_px, height_px, width_mm, height_mm) preserving aspect if only one side is given."""
    h, w = shape
    if width_mm is None and height_mm is None:
        raise ValueError("give --width-mm and/or --height-mm")
    if width_mm is None:
        width_mm = height_mm * w / h
    if height_mm is None:
        height_mm = width_mm * h / w
    W = max(1, int(round(width_mm * px_per_mm)))
    H = max(1, int(round(height_mm * px_per_mm)))
    return W, H, W / px_per_mm, H / px_per_mm


def resize_linear(Y: np.ndarray, W: int, H: int) -> np.ndarray:
    """Lanczos resize of linear luminance (PIL widens the kernel when downscaling)."""
    if Y.shape == (H, W):
        return Y.copy()
    out = np.asarray(Image.fromarray(Y.astype(np.float32), mode="F").resize((W, H), Image.LANCZOS))
    return np.clip(out, 0.0, 1.0)


def tone_map(L_in: np.ndarray, opt: ToneOptions) -> np.ndarray:
    """Input L* (0..100) -> normalised desired lightness t in [0, 1]."""
    black, white = opt.black, opt.white
    if opt.auto_levels:
        black, white = np.percentile(L_in, [0.5, 99.5])
    if white - black < 1e-6:
        return np.ones_like(L_in)
    t = np.clip((L_in - black) / (white - black), 0.0, 1.0)
    return t ** opt.gamma if opt.gamma != 1.0 else t


def correct(t: np.ndarray, profile: dict, dither: bool = True, seed: int = 0):
    """Desired lightness t in [0,1] -> (uint8 gray for XCS, float gray, target L*)."""
    ur = profile["usable_range"]
    L_target = ur["L_min"] + (ur["L_max"] - ur["L_min"]) * t
    g = profile_inverse(profile, L_target)

    # The unburned end of the range maps to exactly 255 (as the profile's LUT does).
    darkens = profile["direction"] == "darkens"
    lut = profile["lut"]["values"]
    unburned = (t >= 1.0) if darkens else (t <= 0.0)
    if (lut[255] if darkens else lut[0]) == 255:
        g = np.where(unburned, 255.0, g)
    else:
        unburned = np.zeros_like(unburned)

    if dither:
        rng = np.random.default_rng(seed)
        d = rng.random(g.shape) + rng.random(g.shape) - 1.0
        gq = np.where(unburned, 255.0, np.round(g + d))
    else:
        gq = np.round(g)
    return np.clip(gq, 0, 255).astype(np.uint8), g, L_target


def uses_ladder(profile: dict) -> bool:
    return bool(profile.get("dither_ladder") and profile.get("light_gap") and profile["direction"] == "darkens")


def correct_with_ladder(t: np.ndarray, profile: dict, dither: bool = True, seed: int = 0):
    """Like :func:`correct`, but tones inside the light gap become dots on bare material.

    Returns (uint8 gray, float gray, target L*, predicted L*, dotted-region mask).
    """
    ur, gap, lad = profile["usable_range"], profile["light_gap"], profile["dither_ladder"]
    L_bare = max(lad["L"])
    L_target = ur["L_min"] + (L_bare - ur["L_min"]) * t
    white = t >= 1.0
    power = (L_target <= gap["L_floor"]) & ~white
    dotted = ~power & ~white

    g = profile_inverse(profile, np.minimum(L_target, gap["L_floor"]))
    if dither:
        rng = np.random.default_rng(seed)
        g_q = np.round(g + rng.random(g.shape) + rng.random(g.shape) - 1.0)
    else:
        g_q = np.round(g)
    cov = np.where(dotted, np.clip(ladder_coverage(lad, L_target), 0.0, 1.0), 0.0)
    dots = error_diffusion(cov, fixed_off=~dotted)

    gray = np.where(power, g_q, np.where(dots, float(lad["dot_gray"]), 255.0))
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    L_pred = np.where(power, predict_L(profile, gray), np.where(white, L_bare, L_target))
    g_float = np.where(power, g, gray.astype(float))
    return gray, g_float, L_target, L_pred, dotted


def predict_L(profile: dict, g: np.ndarray) -> np.ndarray:
    """Expected engraved L* for gray g, from the profile's forward curve."""
    fc = profile["forward_curve"]
    return np.interp(np.asarray(g, float), fc["g"], fc["L"])


@dataclass
class ApplyResult:
    gray: np.ndarray  # uint8 image for XCS
    g_float: np.ndarray
    L_in: np.ndarray
    t: np.ndarray
    L_target: np.ndarray
    width_mm: float
    height_mm: float
    px_per_mm: float
    L_pred: np.ndarray | None = None  # predicted engraved L* (with the dither ladder)
    dotted: np.ndarray | None = None  # pixels rendered as dots on bare material


def apply_profile(
    Y: np.ndarray,
    profile: dict,
    *,
    width_mm: float | None = None,
    height_mm: float | None = None,
    px_per_mm: float | None = None,
    tone: ToneOptions | None = None,
    dither: bool = True,
    seed: int = 0,
    ladder: bool = True,
) -> ApplyResult:
    """Pre-correct luminance ``Y``. With ``ladder`` (default) and a profile that has a
    dither ladder, tones inside the light gap are rendered as dots on bare material."""
    lpc = profile["metadata"].get("lines_per_cm")
    ppm = px_per_mm or (lpc / 10.0 if lpc else 10.0)
    W, H, wmm, hmm = output_size_px(Y.shape, ppm, width_mm, height_mm)
    Yr = resize_linear(Y, W, H)
    L_in = color.y_to_lstar(Yr)
    t = tone_map(L_in, tone or ToneOptions())
    if ladder and uses_ladder(profile):
        gray, g, L_target, L_pred, dotted = correct_with_ladder(t, profile, dither=dither, seed=seed)
        return ApplyResult(gray, g, L_in, t, L_target, wmm, hmm, ppm, L_pred, dotted)
    gray, g, L_target = correct(t, profile, dither=dither, seed=seed)
    return ApplyResult(gray, g, L_in, t, L_target, wmm, hmm, ppm)


def save_gray_png(path: Path, gray: np.ndarray, px_per_mm: float) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dpi = 25.4 * px_per_mm
    Image.fromarray(gray, mode="L").save(path, dpi=(dpi, dpi))


def run(image: Path, profile_path: Path, out: Path, preview: Path | None = None, **kw) -> tuple[ApplyResult, dict]:
    profile = load_profile(profile_path)
    res = apply_profile(load_luminance(image), profile, **kw)
    save_gray_png(out, res.gray, res.px_per_mm)
    if preview is not None:
        from .plots import plot_apply_preview

        plot_apply_preview(res, profile, preview)
    return res, profile
