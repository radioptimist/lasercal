"""Measure an engraved coupon sheet from a photo or scan.

Pipeline, per coupon found in the image
---------------------------------------
1. **Detect** ArUco markers (``DICT_4X4_250``, sub-pixel corners). Coupon ``k``
   owns IDs ``4k..4k+3``; at least 3 of its 4 markers must be found.
2. **Register.** Fit the homography ``H`` (coupon mm -> image px) by least
   squares to all detected marker corners (up to 16 point pairs) and report
   the RMS reprojection error.
3. **Rectify.** The image is decoded to *linear* RGB first, then resampled onto
   a canonical grid of ``r`` px/mm (default 20), so interpolation happens in
   light, not in gamma-encoded code values.
4. **Read the QR** code in the rectified coupon and check that its layout hash
   matches the layout file.
5. **Flat-field.** Lighting multiplies reflectance, ``Y(x,y) = I(x,y) R(x,y)``,
   so we model unburned material in the log domain::

       log Y_bg(u,v) = sum_{i+j<=d} c_ij u^i v^j  +  delta * 1[gap]

   over background pixels (patches, markers, QR and label masked out with a
   margin). ``u, v`` are coupon coordinates scaled to [-1, 1]. ``1[gap]`` marks
   background pixels *inside* the patch-grid bitmap. Pixels outside the bitmap
   are never commanded, so ``exp(delta)`` is the gap white relative to true
   material white. If it is clearly below 1, XCS is firing the tube for white
   pixels (or smoke has stained the gaps). The fit is robust: iteratively
   reweighted least squares with Tukey's biweight, so dust, grain streaks and
   text anti-aliasing do not pull it. The flat field is ``F = exp(poly)``.
6. **Sample** the central ``sample_frac`` (default 55 %) of each patch, away
   from edge effects and tube lag. Per pixel, the relative luminance is
   ``Y / F``. The patch value is ``L* = L*(median(Y/F))``, which equals the
   median of per-pixel L* because L* is monotone. The spread is
   ``1.4826 * MAD`` of per-pixel L*. ``a*`` and ``b*`` are computed relative to
   the material's own white (so unburned material reads a* = b* = 0), which
   shows the hue shift of the burn.

Units: L* is *relative*. Unburned material is 100 by construction. Camera
RGB is not colorimetric, but this relative measure only needs the camera to
be linear after sRGB decoding, which flatbed scanners and phones with HDR
off are, approximately.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import color
from .target import ARUCO_DICT_ID, load_layout, parse_qr_payload

# --------------------------------------------------------------------------
# Image I/O
# --------------------------------------------------------------------------


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as RGB, uint8 or uint16, EXIF orientation applied."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
    if img is None:
        raise FileNotFoundError(f"cannot read image {path}")
    if img.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"unsupported image dtype {img.dtype}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_linear(img: np.ndarray) -> np.ndarray:
    """uint8/uint16 sRGB -> float32 linear RGB in [0, 1] via a lookup table."""
    n = np.iinfo(img.dtype).max
    lut = color.srgb_to_linear(np.arange(n + 1) / n).astype(np.float32)
    return lut[img]


def to_uint8(img: np.ndarray) -> np.ndarray:
    return img if img.dtype == np.uint8 else (img >> 8).astype(np.uint8)


# --------------------------------------------------------------------------
# Detection and registration
# --------------------------------------------------------------------------


def detect_markers(img_u8: np.ndarray) -> dict[int, np.ndarray]:
    """ArUco markers -> {id: (4, 2) corner array, OpenCV order TL TR BR BL}."""
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY) if img_u8.ndim == 3 else img_u8
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID), params)
    found: dict[int, np.ndarray] = {}
    # Normal (dark-on-light) first; then the inverted image, for materials that
    # engrave lighter (slate, anodised aluminium). The inverted pass only fills
    # IDs the normal pass missed, so it cannot override a good detection.
    for img in (gray, 255 - gray):
        corners, ids, _ = det.detectMarkers(img)
        if ids is None:
            continue
        for i, c in zip(ids.ravel(), corners):
            found.setdefault(int(i), c.reshape(4, 2).astype(np.float64))
    return found


def coupon_by_index(layout: dict, k: int) -> dict:
    """The coupon whose ``index`` is k (indices need not start at 0)."""
    for cp in layout["coupons"]:
        if cp["index"] == k:
            return cp
    raise ValueError(f"coupon {k} is not in the layout")


def apply_h(H: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:]


def coupon_homography(
    markers: dict[int, np.ndarray], layout: dict, k: int, min_markers: int = 3
) -> tuple[np.ndarray, int, float] | None:
    """Least-squares homography coupon-mm -> image-px for coupon ``k``.

    Returns (H, markers used, RMS reprojection error in px), or None.
    """
    geom = layout["coupon"]
    src, dst = [], []
    for corner, mid in enumerate(coupon_by_index(layout, k)["marker_ids"]):
        if mid in markers:
            src.append(np.asarray(geom["markers"][corner]["corners_mm"], float))
            dst.append(markers[mid])

    def fit(s, d):
        S, D = np.concatenate(s), np.concatenate(d)
        H, _ = cv2.findHomography(S, D, 0)
        if H is None:
            return None, np.inf, []
        per = [float(np.sqrt(np.mean(np.sum((apply_h(H, a) - b) ** 2, axis=1)))) for a, b in zip(s, d)]
        rms = float(np.sqrt(np.mean(np.sum((apply_h(H, S) - D) ** 2, axis=1))))
        return H, rms, per

    if len(src) < min_markers:
        return None
    H, rms, per = fit(src, dst)
    # One bad detection (wrong polarity, partly occluded) can be dropped if
    # enough markers remain: refit without the worst marker if it disagrees.
    if H is not None and len(src) > min_markers and max(per) > 3.0:
        worst = int(np.argmax(per))
        s2 = [s for i, s in enumerate(src) if i != worst]
        d2 = [d for i, d in enumerate(dst) if i != worst]
        H2, rms2, _ = fit(s2, d2)
        if H2 is not None and rms2 < rms / 2:
            H, rms, src = H2, rms2, s2
    if H is None:
        return None
    return H, len(src), rms


def manual_homography(img_u8: np.ndarray, layout: dict, k: int) -> np.ndarray | None:
    """Fallback: the user clicks the four marker centres of coupon ``k``.

    Order: top-left, top-right, bottom-right, bottom-left, as labeled on the
    coupon (i.e. the corners of the *coupon*, regardless of photo rotation).
    """
    import matplotlib.pyplot as plt

    geom = layout["coupon"]
    centres_mm = np.array([np.mean(m["corners_mm"], axis=0) for m in geom["markers"]])
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(img_u8)
    ax.set_title(
        f"Coupon #{k}: click the CENTRES of its 4 markers: TL, TR, BR, BL (as printed).\n"
        "Right-click undoes the last point; press Enter to finish (fewer than 4 skips this coupon)."
    )
    try:
        pts = plt.ginput(4, timeout=0)
    finally:
        plt.close(fig)
    if len(pts) < 4:
        return None
    H, _ = cv2.findHomography(centres_mm, np.array(pts, float), 0)
    return H


# --------------------------------------------------------------------------
# Rectification and masks
# --------------------------------------------------------------------------


def rect_to_mm(r: float) -> np.ndarray:
    """Rectified pixel (centre convention) -> coupon mm."""
    return np.array([[1 / r, 0, 0.5 / r], [0, 1 / r, 0.5 / r], [0, 0, 1]])


def rectify(lin: np.ndarray, H: np.ndarray, size_mm, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample linear RGB onto the canonical coupon grid. Returns (img, valid)."""
    W, Hh = int(round(size_mm[0] * r)), int(round(size_mm[1] * r))
    M = H @ rect_to_mm(r)
    out = cv2.warpPerspective(
        lin, M, (W, Hh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(-1, -1, -1),
    )
    valid = out.min(axis=-1) >= 0
    return out, valid


def _rect_mask(shape, rect_mm, r, grow_mm=0.0) -> np.ndarray:
    x, y, w, h = rect_mm
    m = np.zeros(shape, bool)
    x0, y0 = max(int(np.floor((x - grow_mm) * r)), 0), max(int(np.floor((y - grow_mm) * r)), 0)
    x1, y1 = int(np.ceil((x + w + grow_mm) * r)), int(np.ceil((y + h + grow_mm) * r))
    m[y0:y1, x0:x1] = True
    return m


def background_masks(layout: dict, shape, r: float, margin_mm: float | None = None):
    """(background, gap) boolean masks on the rectified grid.

    ``gap`` is the subset of background inside the patch-grid bitmap.
    """
    geom = layout["coupon"]
    gap_mm = layout["spec"]["gap_mm"]
    if margin_mm is None:
        margin_mm = min(0.7, 0.25 * gap_mm)
    bg = np.ones(shape, bool)
    edge = max(1, int(round(0.5 * r)))
    bg[:edge] = bg[-edge:] = False
    bg[:, :edge] = bg[:, -edge:] = False
    for p in geom["patches"]:
        bg &= ~_rect_mask(shape, p["rect"], r, margin_mm)
    for m in geom["markers"]:
        bg &= ~_rect_mask(shape, m["rect"], r, 1.0)
    for key in ("qr_rect", "label_rect"):
        if geom.get(key):
            bg &= ~_rect_mask(shape, geom[key], r, 1.0)
    gap = bg & _rect_mask(shape, geom["grid_rect"], r)
    return bg, gap


# --------------------------------------------------------------------------
# Flat field
# --------------------------------------------------------------------------


def _poly_terms(degree: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]


@dataclass
class FlatField:
    coef: np.ndarray
    degree: int
    shape: tuple[int, int]
    gap_ratio: float  # gap white / margin white (exp(delta))
    resid_L: float  # robust scatter of background around the model, in L*
    range_ratio: float  # max/min of the illumination field over the coupon

    def evaluate(self) -> np.ndarray:
        h, w = self.shape
        v = np.linspace(-1, 1, h, dtype=np.float64)[:, None]
        u = np.linspace(-1, 1, w, dtype=np.float64)[None, :]
        acc = np.zeros((h, w))
        for c, (i, j) in zip(self.coef, _poly_terms(self.degree)):
            acc += c * (u**i) * (v**j)
        return np.exp(acc)


def fit_flat_field(
    Y: np.ndarray, bg: np.ndarray, gap: np.ndarray, degree: int = 2, max_samples: int = 60000, seed: int = 0
) -> FlatField:
    """Robust (Tukey IRLS) polynomial fit to log Y over background pixels.

    The extra regressor ``1[gap]`` absorbs any difference between in-bitmap
    white and true unburned material, so it cannot bias the lighting model.
    """
    h, w = Y.shape
    rows, cols = np.nonzero(bg & (Y > 0))
    if len(rows) < 50:
        raise RuntimeError("too few background pixels for flat-fielding")
    rng = np.random.default_rng(seed)
    if len(rows) > max_samples:
        sel = rng.choice(len(rows), max_samples, replace=False)
        rows, cols = rows[sel], cols[sel]
    u = cols / (w - 1) * 2 - 1
    v = rows / (h - 1) * 2 - 1
    terms = _poly_terms(degree)
    g = gap[rows, cols].astype(float)
    has_gap = g.any() and not g.all()
    A = np.column_stack([u**i * v**j for i, j in terms] + ([g] if has_gap else []))
    z = np.log(Y[rows, cols])

    wts = np.ones(len(z))
    for _ in range(15):
        sw = np.sqrt(wts)
        coef, *_ = np.linalg.lstsq(A * sw[:, None], z * sw, rcond=None)
        res = z - A @ coef
        s = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-9
        t = res / (4.685 * s)
        new = np.where(np.abs(t) < 1, (1 - t**2) ** 2, 0.0)
        if np.allclose(new, wts, atol=1e-4):
            break
        wts = new

    delta = coef[-1] if has_gap else 0.0
    poly = coef[: len(terms)]
    # Residual scatter in L* at white: dL*/dlnY = (116/3) * f(1) = 38.67 at Y = Yn.
    resid_L = float(116.0 / 3.0 * s)
    ff = FlatField(poly, degree, (h, w), float(np.exp(delta)), resid_L, 1.0)
    F = ff.evaluate()
    ff.range_ratio = float(F.max() / F.min())
    return ff


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------


@dataclass
class CouponResult:
    index: int
    settings: dict
    H: np.ndarray
    n_markers: int
    reproj_rms_px: float
    manual: bool
    qr: dict | None
    qr_hash_ok: bool | None
    flat: FlatField
    clipped_frac: float
    px_per_mm_photo: float
    patches: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rect_srgb: np.ndarray | None = None  # flat-corrected, for debug
    bg_mask: np.ndarray | None = None

    @property
    def gap_dL(self) -> float:
        return float(color.y_to_lstar(self.flat.gap_ratio) - 100.0)


def _read_qr(rect_lin: np.ndarray, layout: dict, r: float) -> dict | None:
    rect = layout["coupon"].get("qr_rect")
    if not rect:
        return None
    x, y, w, h = rect
    pad = 3.0
    y0, y1 = max(int((y - pad) * r), 0), int((y + h + pad) * r)
    x0, x1 = max(int((x - pad) * r), 0), int((x + w + pad) * r)
    crop = rect_lin[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    gray = np.clip(color.linear_to_srgb(np.clip(crop, 0, 1) @ color.M_RGB_TO_XYZ[1]), 0, 1)
    gray = (gray * 255).astype(np.uint8)
    det = cv2.QRCodeDetector()
    eq = cv2.equalizeHist(gray)
    for img in (gray, eq, 255 - eq):  # last: light-on-dark (lightening materials)
        text, _, _ = det.detectAndDecode(img)
        info = parse_qr_payload(text) if text else {}
        if info:
            return info
    return None


def measure_coupon(
    lin: np.ndarray,
    clip_mask: np.ndarray,
    layout: dict,
    k: int,
    H: np.ndarray,
    *,
    r: float = 20.0,
    sample_frac: float = 0.55,
    flat_degree: int = 2,
    keep_debug: bool = False,
) -> CouponResult:
    geom = layout["coupon"]
    cp = coupon_by_index(layout, k)
    size = geom["size_mm"]
    rect, valid = rectify(lin, H, size, r)
    shape = rect.shape[:2]

    # Photo resolution at the coupon centre: |dpx/dmm| from the homography Jacobian.
    c = np.array(size) / 2
    d = apply_h(H, [c, c + [1, 0], c + [0, 1]])
    ex, ey = d[1] - d[0], d[2] - d[0]
    ppm_photo = float(np.sqrt(abs(ex[0] * ey[1] - ex[1] * ey[0])))

    qr = _read_qr(rect, layout, r)
    qr_ok = None if qr is None else (qr.get("layout_hash") == layout["layout_hash"] and qr.get("index") == k)

    Y = rect @ color.M_RGB_TO_XYZ[1].astype(np.float32)
    bg, gap = background_masks(layout, shape, r)
    bg &= valid
    gap &= valid
    ff = fit_flat_field(Y, bg, gap, flat_degree)
    F = ff.evaluate().astype(np.float32)

    # Material-white chromaticity, for a*/b* relative to the material itself.
    xyz = rect @ color.M_RGB_TO_XYZ.T.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        bgY = xyz[..., 1][bg & ~gap] if (bg & ~gap).any() else xyz[..., 1][bg]
        bgX = xyz[..., 0][bg & ~gap] if (bg & ~gap).any() else xyz[..., 0][bg]
        bgZ = xyz[..., 2][bg & ~gap] if (bg & ~gap).any() else xyz[..., 2][bg]
        xw = float(np.median(bgX / bgY))
        zw = float(np.median(bgZ / bgY))

    # Clipping: fraction of saturated pixels within the coupon (any channel).
    clip_rect = cv2.warpPerspective(
        clip_mask.astype(np.uint8), H @ rect_to_mm(r), (shape[1], shape[0]),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    ).astype(bool)
    clipped = float(clip_rect[valid].mean()) if valid.any() else 0.0

    res = CouponResult(
        index=k, settings=dict(cp["settings"]), H=H, n_markers=0, reproj_rms_px=float("nan"), manual=False,
        qr=qr, qr_hash_ok=qr_ok, flat=ff, clipped_frac=clipped, px_per_mm_photo=ppm_photo,
    )

    half = sample_frac / 2
    for p in geom["patches"]:
        x, y, w, h = p["rect"]
        cx, cy = x + w / 2, y + h / 2
        y0, y1 = int(round((cy - half * h) * r)), int(round((cy + half * h) * r))
        x0, x1 = int(round((cx - half * w) * r)), int(round((cx + half * w) * r))
        sl = np.s_[y0:y1, x0:x1]
        ok = valid[sl] & (F[sl] > 0)
        n = int(ok.sum())
        row = {"patch_id": p["id"], "level": p["level"], "x_mm": p["center_mm"][0], "y_mm": p["center_mm"][1], "n_px": n}
        if n < 10:
            row.update(L=float("nan"), a=float("nan"), b=float("nan"), L_mad=float("nan"))
        else:
            f = F[sl][ok]
            rel = np.column_stack([xyz[sl][ok][:, 0] / (f * xw), Y[sl][ok] / f, xyz[sl][ok][:, 2] / (f * zw)])
            Lpx = color.y_to_lstar(np.clip(rel[:, 1], 0, None))
            med = np.median(rel, axis=0)
            lab = color.xyz_to_lab(med, white=np.ones(3))
            row.update(
                L=float(np.median(Lpx)),
                a=float(lab[1]),
                b=float(lab[2]),
                L_mad=float(1.4826 * np.median(np.abs(Lpx - np.median(Lpx)))),
            )
        res.patches.append(row)

    if keep_debug:
        corrected = np.clip(rect / F[..., None] * 0.9, 0, 1)
        res.rect_srgb = (color.linear_to_srgb(corrected) * 255).astype(np.uint8)
        res.bg_mask = bg
    return res


def _settings_from(res: CouponResult) -> dict:
    """Layout settings, filled in from the QR where the layout is blank."""
    s = dict(res.settings)
    if res.qr and res.qr_hash_ok:
        for key in ("speed_mm_s", "power_pct", "lines_per_cm"):
            if s.get(key) is None and res.qr.get(key) is not None:
                s[key] = res.qr[key]
    return s


def _check(res: CouponResult, layout: dict) -> None:
    w = res.warnings
    if res.qr is not None and not res.qr_hash_ok:
        w.append(
            f"QR says layout {res.qr.get('layout_hash')} coupon {res.qr.get('index')}, "
            f"but the layout file is {layout['layout_hash']}: wrong layout file?"
        )
    if res.reproj_rms_px > 2.0:
        w.append(f"marker reprojection error {res.reproj_rms_px:.1f} px: lens distortion or a warped coupon?")
    if res.clipped_frac > 0.002:
        w.append(f"{100 * res.clipped_frac:.1f}% of pixels are clipped: lower the exposure")
    if res.gap_dL < -0.75:
        w.append(
            f"gaps between patches are {-res.gap_dL:.1f} L* darker than the unburned margin: "
            "XCS may be firing the tube on white pixels, or smoke stained the surface"
        )
    if res.flat.resid_L > 2.5:
        w.append(f"background scatter {res.flat.resid_L:.1f} L*: uneven lighting, glare or strong grain")
    if res.flat.range_ratio > 1.5:
        w.append(f"lighting varies {res.flat.range_ratio:.2f}x across the coupon: use more even light")
    if res.px_per_mm_photo < 4:
        w.append(f"only {res.px_per_mm_photo:.1f} photo px per mm: get closer or use a higher resolution")
    bad = [p["patch_id"] for p in res.patches if not np.isfinite(p["L"])]
    if bad:
        w.append(f"{len(bad)} patch(es) not measurable (outside the photo?)")


def measure_image(
    img: np.ndarray,
    layout: dict,
    *,
    r: float = 20.0,
    sample_frac: float = 0.55,
    flat_degree: int = 2,
    coupons: list[int] | None = None,
    manual: bool = False,
    keep_debug: bool = False,
) -> tuple[list[CouponResult], dict[int, np.ndarray]]:
    """Measure every coupon of ``layout`` that is visible in ``img``."""
    img_u8 = to_uint8(img)
    markers = detect_markers(img_u8)
    lin = to_linear(img)
    clip_mask = img.max(axis=-1) >= np.iinfo(img.dtype).max - (1 if img.dtype == np.uint8 else 64)

    wanted = coupons if coupons is not None else [cp["index"] for cp in layout["coupons"]]
    results = []
    for k in wanted:
        coupon_by_index(layout, k)  # raises if absent
        found = coupon_homography(markers, layout, k)
        used_manual = False
        if found is None:
            if not manual:
                continue
            H = manual_homography(img_u8, layout, k)
            if H is None:
                continue
            found, used_manual = (H, 0, float("nan")), True
        H, n_mk, rms = found
        res = measure_coupon(lin, clip_mask, layout, k, H, r=r, sample_frac=sample_frac,
                             flat_degree=flat_degree, keep_debug=keep_debug)
        res.n_markers, res.reproj_rms_px, res.manual = n_mk, rms, used_manual
        res.settings = _settings_from(res)
        _check(res, layout)
        results.append(res)
    return results, markers


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

PATCH_FIELDS = ["coupon", "speed_mm_s", "power_pct", "lines_per_cm", "patch_id", "level",
                "L", "a", "b", "L_mad", "n_px", "x_mm", "y_mm"]
LEVEL_FIELDS = ["coupon", "speed_mm_s", "power_pct", "lines_per_cm", "level",
                "L", "L_sd", "L_mad", "a", "b", "n_patches"]


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if not np.isfinite(v) else f"{v:.4f}".rstrip("0").rstrip(".")
    return v


def per_level(res: CouponResult) -> list[dict]:
    """Aggregate repeats: mean L over patches of each level (and their SD)."""
    rows = []
    levels = sorted({p["level"] for p in res.patches})
    for g in levels:
        ps = [p for p in res.patches if p["level"] == g and np.isfinite(p["L"])]
        if not ps:
            continue
        L = np.array([p["L"] for p in ps])
        rows.append(
            {
                "level": g,
                "L": float(L.mean()),
                "L_sd": float(L.std(ddof=1)) if len(L) > 1 else float("nan"),
                "L_mad": float(np.sqrt(np.mean([p["L_mad"] ** 2 for p in ps]))),
                "a": float(np.mean([p["a"] for p in ps])),
                "b": float(np.mean([p["b"] for p in ps])),
                "n_patches": len(ps),
            }
        )
    return rows


def write_results(results: list[CouponResult], layout: dict, out: Path, image_path: str | None = None) -> dict:
    """Write ``out`` (per patch), ``<stem>_levels.csv`` and ``<stem>.json``."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    levels_path = out.with_name(out.stem + "_levels.csv")
    json_path = out.with_suffix(".json")

    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, PATCH_FIELDS)
        wr.writeheader()
        for res in results:
            for p in res.patches:
                wr.writerow({k: _fmt(v) for k, v in {"coupon": res.index, **res.settings, **p}.items() if k in PATCH_FIELDS})
    with open(levels_path, "w", newline="") as f:
        wr = csv.DictWriter(f, LEVEL_FIELDS)
        wr.writeheader()
        for res in results:
            for row in per_level(res):
                wr.writerow({k: _fmt(v) for k, v in {"coupon": res.index, **res.settings, **row}.items() if k in LEVEL_FIELDS})

    summary = {
        "image": image_path,
        "layout_hash": layout["layout_hash"],
        "spec": layout["spec"],
        "coupons": [
            {
                "index": r.index,
                "settings": r.settings,
                "markers_used": r.n_markers,
                "manual": r.manual,
                "reprojection_rms_px": None if not np.isfinite(r.reproj_rms_px) else round(r.reproj_rms_px, 3),
                "photo_px_per_mm": round(r.px_per_mm_photo, 2),
                "qr": r.qr,
                "qr_layout_match": r.qr_hash_ok,
                "gap_minus_margin_L": round(r.gap_dL, 3),
                "background_scatter_L": round(r.flat.resid_L, 3),
                "lighting_range_ratio": round(r.flat.range_ratio, 4),
                "clipped_fraction": round(r.clipped_frac, 5),
                "homography_mm_to_px": r.H.tolist(),
                "warnings": r.warnings,
            }
            for r in results
        ],
    }
    json_path.write_text(json.dumps(summary, indent=1))
    return {"patches": str(out), "levels": str(levels_path), "summary": str(json_path)}


# --------------------------------------------------------------------------
# Debug overlay
# --------------------------------------------------------------------------


def write_debug(path: Path, img: np.ndarray, layout: dict, results: list[CouponResult],
                markers: dict[int, np.ndarray], r: float, sample_frac: float) -> list[str]:
    """Overview of the photo + one rectified, flat-corrected panel per coupon."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    over = cv2.cvtColor(to_uint8(img), cv2.COLOR_RGB2BGR).copy()
    sc = max(over.shape[:2]) / 1600
    th = max(1, int(round(2 * sc)))
    geom = layout["coupon"]
    for mid, c in markers.items():
        cv2.polylines(over, [c.astype(np.int32)], True, (0, 255, 0), th)
        cv2.putText(over, str(mid), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * sc, (0, 255, 0), th)
    half = sample_frac / 2
    for res in results:
        W, H = geom["size_mm"]
        outline = apply_h(res.H, [[0, 0], [W, 0], [W, H], [0, H]])
        cv2.polylines(over, [outline.astype(np.int32)], True, (255, 128, 0), th)
        for p in geom["patches"]:
            x, y, w, h = p["rect"]
            cx, cy = x + w / 2, y + h / 2
            box = [[cx - half * w, cy - half * h], [cx + half * w, cy - half * h],
                   [cx + half * w, cy + half * h], [cx - half * w, cy + half * h]]
            cv2.polylines(over, [apply_h(res.H, box).astype(np.int32)], True, (0, 220, 255), max(1, th // 2))
        tag = f"#{res.index}" + (" QR ok" if res.qr_hash_ok else (" QR mismatch" if res.qr else " no QR"))
        org = apply_h(res.H, [[2, -2]])[0].astype(int)
        cv2.putText(over, tag, tuple(org), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * sc, (255, 0, 255), th + 1)
    over = cv2.resize(over, (int(over.shape[1] / sc), int(over.shape[0] / sc)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), over)
    written = [str(path)]

    for res in results:
        if res.rect_srgb is None:
            continue
        pan = cv2.cvtColor(res.rect_srgb, cv2.COLOR_RGB2BGR).copy()
        tint = pan.copy()
        tint[res.bg_mask] = (0.6 * tint[res.bg_mask] + 0.4 * np.array([255, 160, 60])).astype(np.uint8)
        pan = tint
        for p, m in zip(geom["patches"], res.patches):
            x, y, w, h = p["rect"]
            cx, cy = x + w / 2, y + h / 2
            p0 = (int((cx - half * w) * r), int((cy - half * h) * r))
            p1 = (int((cx + half * w) * r), int((cy + half * h) * r))
            cv2.rectangle(pan, p0, p1, (0, 0, 255), 2)
            txt = f"{p['level']}:{m['L']:.0f}" if np.isfinite(m["L"]) else f"{p['level']}:--"
            cv2.putText(pan, txt, (int(x * r) + 2, int((y + h) * r) + int(0.9 * r)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.03 * r, (0, 0, 0), 1, cv2.LINE_AA)
        f = path.with_name(f"{path.stem}_c{res.index}{path.suffix}")
        cv2.imwrite(str(f), pan)
        written.append(str(f))
    return written


def run(image: Path, layout_path: Path, out: Path, debug: Path | None = None, **kw):
    layout = load_layout(layout_path)
    img = load_image(image)
    results, markers = measure_image(img, layout, keep_debug=debug is not None, **kw)
    paths = write_results(results, layout, out, str(image))
    if debug is not None:
        paths["debug"] = write_debug(debug, img, layout, results, markers, kw.get("r", 20.0), kw.get("sample_frac", 0.55))
    return results, markers, paths
