"""Measure an engraved coupon sheet from a photo or scan.

Pipeline, per sheet found in the image
--------------------------------------
1. **Detect** the sheet's four ArUco markers (``DICT_4X4_250``, sub-pixel
   corners); at least 3 must be found.
2. **Register.** Fit the homography ``H`` (sheet mm -> image px) by least
   squares to all detected marker corners (up to 16 point pairs) and report
   the RMS reprojection error.
3. **Rectify.** The image is decoded to *linear* RGB first, then resampled onto
   a canonical grid of ``r`` px/mm (default 20), so interpolation happens in
   light, not in gamma-encoded code values.
4. **Align each block.** The markers fix the sheet as a whole, but a smudged or
   missing marker, or a board that isn't perfectly flat, can leave individual
   blocks a millimetre or more from where the markers predict. Each block is
   therefore located by its own pattern: the expected patch darkness (from its
   gray levels) is correlated with the rectified image (normalised
   cross-correlation) within +/-5 mm of the predicted position, and the block
   is measured where the correlation peaks (sub-pixel, parabolic fit). The
   absolute correlation is used, so materials that engrave lighter (slate) align
   too. Shifts over 1 mm are reported.
5. **Read the QR** code and check that its layout hash matches the layout file.
6. **Flat-field.** Lighting multiplies reflectance, ``Y(x,y) = I(x,y) R(x,y)``,
   so we model unburned material in the log domain::

       log Y_bg(u,v) = sum_{i+j<=d} c_ij u^i v^j  +  delta * 1[gap]

   over background pixels (patches, markers, QR and block numbers masked out
   with a margin). ``u, v`` are sheet coordinates scaled to [-1, 1].
   ``1[gap]`` marks background pixels *inside* a block's bitmap. Pixels outside
   the bitmaps are never commanded, so ``exp(delta)`` is the gap white relative to true
   material white. If it is clearly below 1, XCS is firing the tube for white
   pixels (or smoke has stained the gaps). The fit is robust: iteratively
   reweighted least squares with Tukey's biweight, so dust, grain streaks and
   text anti-aliasing do not pull it. The flat field is ``F = exp(poly)``.
7. **Sample** the central ``sample_frac`` (default 45 %) of each patch of each
   block (one result per block, i.e. per laser setting), away
   from edge effects and tube lag. Per pixel, the relative luminance is
   ``Y / F``. The patch value is ``L* = L*(median(Y/F))``, which equals the
   median of per-pixel L* because L* is monotone. The spread is
   ``1.4826 * MAD`` of per-pixel L*.

Units: L* is *relative*. Unburned material is 100 by construction. Camera
RGB is not colorimetric, but this relative measure only needs the camera to
be linear after sRGB decoding, which flatbed scanners and phones with HDR
off are, approximately.
"""

from __future__ import annotations

import copy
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


# Detection passes, most precise first. Real engravings can give pale,
# low-contrast markers (deep but barely darkened, with shadowed edges), which
# the default detector misses: its adaptive-threshold windows (max 23 px) are
# smaller than one marker cell in a typical photo, so a solid cell has no
# local contrast. Later passes widen the windows, use the blue channel (most
# contrast between maple/basswood and char), smooth away grain, and finally
# relax the decoder. Each pass also tries the inverted image (materials that
# engrave lighter). Only IDs that exist in the layout are kept, so the lenient
# passes cannot add wood-grain false positives.
_WIDE = dict(adaptiveThreshWinSizeMin=15, adaptiveThreshWinSizeMax=151, adaptiveThreshWinSizeStep=20)
_LENIENT = dict(_WIDE, perspectiveRemoveIgnoredMarginPerCell=0.3, errorCorrectionRate=1.0,
                polygonalApproxAccuracyRate=0.05)
_PASSES = [  # (channel, blur sigma px, detector parameter overrides)
    ("gray", 0, {}),
    ("gray", 0, _WIDE),
    ("blue", 0, _WIDE),
    ("gray", 2, _WIDE),
    ("blue", 2, _WIDE),
    ("blue", 3, _WIDE),
    ("gray", 3, _LENIENT),
    ("blue", 3, _LENIENT),
    ("blue", 2, _LENIENT),
]


def detect_markers(img_u8: np.ndarray, valid_ids: set[int] | None = None) -> dict[int, np.ndarray]:
    """ArUco markers -> {id: (4, 2) corner array, OpenCV order TL TR BR BL}.

    With ``valid_ids`` (the layout's marker IDs), runs the passes above until
    every valid ID is found, keeping only valid IDs; a marker found by several
    passes gets the candidate closest to the per-corner median of all of
    them. Without ``valid_ids``, only the first (standard) pass runs.
    """
    if img_u8.ndim == 2:
        img_u8 = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB)
    chans = {"gray": cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY), "blue": np.ascontiguousarray(img_u8[..., 2])}
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    cands: dict[int, list[np.ndarray]] = {}
    for chan, blur, overrides in _PASSES if valid_ids else _PASSES[:1]:
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        for k, v in overrides.items():
            setattr(params, k, v)
        det = cv2.aruco.ArucoDetector(dictionary, params)
        g = cv2.GaussianBlur(chans[chan], (0, 0), blur) if blur else chans[chan]
        for im in (g, 255 - g):
            corners, ids, _ = det.detectMarkers(im)
            if ids is None:
                continue
            for i, c in zip(ids.ravel(), corners):
                if valid_ids is None or int(i) in valid_ids:
                    cands.setdefault(int(i), []).append(c.reshape(4, 2).astype(np.float64))
        if valid_ids and valid_ids <= cands.keys():
            break
    found = {}
    for i, cs in cands.items():
        med = np.median(np.stack(cs), axis=0)
        found[i] = min(cs, key=lambda c: float(np.abs(c - med).sum()))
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


def sheet_homography(
    markers: dict[int, np.ndarray], layout: dict, min_markers: int = 3
) -> tuple[np.ndarray, int, float] | None:
    """Least-squares homography sheet-mm -> image-px from the frame markers.

    Returns (H, markers used, RMS reprojection error in px), or None.
    """
    src, dst = [], []
    for m in layout["frame"]["markers"]:
        if m["id"] in markers:
            src.append(np.asarray(m["corners_mm"], float))
            dst.append(markers[m["id"]])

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


# --------------------------------------------------------------------------
# Rectification and masks
# --------------------------------------------------------------------------


def rect_to_mm(r: float) -> np.ndarray:
    """Rectified pixel (centre convention) -> sheet mm."""
    return np.array([[1 / r, 0, 0.5 / r], [0, 1 / r, 0.5 / r], [0, 0, 1]])


def rectify(lin: np.ndarray, H: np.ndarray, size_mm, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample linear RGB onto the canonical sheet grid. Returns (img, valid)."""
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


def _shift(rect, ox, oy):
    x, y, w, h = rect
    return [x + ox, y + oy, w, h]


def background_masks(layout: dict, shape, r: float, margin_mm: float | None = None):
    """(background, gap) boolean masks on the rectified sheet grid.

    ``gap`` is the subset of background inside a block's bitmap.
    """
    frame, block = layout["frame"], layout["block"]
    gap_mm = layout["spec"]["gap_mm"]
    if margin_mm is None:
        margin_mm = min(0.7, 0.25 * gap_mm)
    bg = np.ones(shape, bool)
    edge = max(1, int(round(0.5 * r)))
    bg[:edge] = bg[-edge:] = False
    bg[:, :edge] = bg[:, -edge:] = False
    in_blocks = np.zeros(shape, bool)
    bw, bh = block["size_mm"]
    for cp in layout["coupons"]:
        ox, oy = cp["offset_mm"]
        in_blocks |= _rect_mask(shape, [ox, oy, bw, bh], r)
        for p in block["patches"]:
            bg &= ~_rect_mask(shape, _shift(p["rect"], ox, oy), r, margin_mm)
        if block.get("number_rect"):
            bg &= ~_rect_mask(shape, _shift(block["number_rect"], ox, oy), r, margin_mm)
    for m in frame["markers"]:
        bg &= ~_rect_mask(shape, m["rect"], r, 1.0)
    if frame.get("qr_rect"):
        bg &= ~_rect_mask(shape, frame["qr_rect"], r, 1.0)
    return bg, bg & in_blocks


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
    qr: dict | None
    qr_hash_ok: bool | None
    flat: FlatField
    clipped_frac: float
    px_per_mm_photo: float
    patches: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    shift_mm: tuple[float, float] = (0.0, 0.0)  # found position minus marker-predicted position
    align_score: float | None = None  # |normalised correlation| of the block pattern

    @property
    def gap_dL(self) -> float:
        return float(color.y_to_lstar(self.flat.gap_ratio) - 100.0)


def _read_qr(rect_lin: np.ndarray, layout: dict, r: float) -> dict | None:
    rect = layout["frame"].get("qr_rect")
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


ALIGN_SEARCH_MM = 5.0
ALIGN_MIN_SCORE = 0.25


def _block_template(layout: dict, r: float) -> np.ndarray:
    """Expected darkness of one block on the rectified grid: (255 - gray) / 255 per patch."""
    bw, bh = layout["block"]["size_mm"]
    t = np.zeros((int(round(bh * r)), int(round(bw * r))), np.float32)
    for p in layout["block"]["patches"]:
        x, y, w, h = p["rect"]
        t[int(round(y * r)):int(round((y + h) * r)), int(round(x * r)):int(round((x + w) * r))] = (255 - p["level"]) / 255
    return t


def _parabola(a: float, b: float, c: float) -> float:
    d = a - 2 * b + c
    return 0.0 if d == 0 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))


def align_blocks(Y: np.ndarray, valid: np.ndarray, layout: dict, r: float,
                 search_mm: float = ALIGN_SEARCH_MM) -> dict[int, tuple[float, float, float]]:
    """{block index: (dx_mm, dy_mm, |score|)} where each block's pattern is found."""
    ref = float(np.percentile(Y[valid], 95)) if valid.any() else 1.0
    dark = (100.0 - color.y_to_lstar(np.clip(Y / max(ref, 1e-6), 0, 2))).astype(np.float32)
    dark[~valid] = 0
    tmpl = _block_template(layout, r)
    th, tw = tmpl.shape
    m = int(round(search_mm * r))
    out = {}
    for cp in layout["coupons"]:
        ox, oy = cp["offset_mm"]
        x0, y0 = int(round(ox * r)) - m, int(round(oy * r)) - m
        xs, ys = max(x0, 0), max(y0, 0)
        win = dark[ys:y0 + th + 2 * m, xs:x0 + tw + 2 * m]
        if win.shape[0] < th or win.shape[1] < tw:
            out[cp["index"]] = (0.0, 0.0, 0.0)
            continue
        res = np.abs(cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED))
        _, score, _, (lx, ly) = cv2.minMaxLoc(res)
        fx = _parabola(res[ly, lx - 1], res[ly, lx], res[ly, lx + 1]) if 0 < lx < res.shape[1] - 1 else 0.0
        fy = _parabola(res[ly - 1, lx], res[ly, lx], res[ly + 1, lx]) if 0 < ly < res.shape[0] - 1 else 0.0
        dx = (xs + lx + fx - (x0 + m)) / r
        dy = (ys + ly + fy - (y0 + m)) / r
        out[cp["index"]] = (dx, dy, float(score))
    return out


def measure_sheet(
    lin: np.ndarray,
    clip_mask: np.ndarray,
    layout: dict,
    H: np.ndarray,
    *,
    r: float = 20.0,
    sample_frac: float = 0.45,
    flat_degree: int = 2,
) -> list[CouponResult]:
    """Rectify the whole sheet once, flat-field it once, and sample every block."""
    size = layout["sheet_size_mm"]
    rect, valid = rectify(lin, H, size, r)
    shape = rect.shape[:2]

    # Photo resolution at the sheet centre: |dpx/dmm| from the homography Jacobian.
    c = np.array(size) / 2
    d = apply_h(H, [c, c + [1, 0], c + [0, 1]])
    ex, ey = d[1] - d[0], d[2] - d[0]
    ppm_photo = float(np.sqrt(abs(ex[0] * ey[1] - ex[1] * ey[0])))

    qr = _read_qr(rect, layout, r)
    first = layout["coupons"][0]["index"]
    qr_ok = None if qr is None else (qr.get("layout_hash") == layout["layout_hash"].lower() and qr.get("index") == first)

    Y = rect @ color.M_RGB_TO_XYZ[1].astype(np.float32)

    # Measure each block where its pattern actually is (see module docstring, step 4).
    found = align_blocks(Y, valid, layout, r)
    placed = copy.deepcopy(layout)
    for cp in placed["coupons"]:
        dx, dy, score = found[cp["index"]]
        if score >= ALIGN_MIN_SCORE:
            cp["offset_mm"] = [cp["offset_mm"][0] + dx, cp["offset_mm"][1] + dy]
    layout = placed

    bg, gap = background_masks(layout, shape, r)
    bg &= valid
    gap &= valid
    ff = fit_flat_field(Y, bg, gap, flat_degree)
    F = ff.evaluate().astype(np.float32)

    # Clipping: fraction of saturated pixels within the sheet (any channel).
    clip_rect = cv2.warpPerspective(
        clip_mask.astype(np.uint8), H @ rect_to_mm(r), (shape[1], shape[0]),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    ).astype(bool)
    clipped = float(clip_rect[valid].mean()) if valid.any() else 0.0

    half = sample_frac / 2
    results = []
    for cp in layout["coupons"]:
        ox, oy = cp["offset_mm"]
        dx, dy, score = found[cp["index"]]
        res = CouponResult(
            index=cp["index"], settings=dict(cp["settings"]), H=H, n_markers=0, reproj_rms_px=float("nan"),
            qr=qr, qr_hash_ok=qr_ok, flat=ff, clipped_frac=clipped, px_per_mm_photo=ppm_photo,
            shift_mm=(dx, dy) if score >= ALIGN_MIN_SCORE else (0.0, 0.0), align_score=score,
        )
        for p in layout["block"]["patches"]:
            x, y, w, h = _shift(p["rect"], ox, oy)
            cx, cy = x + w / 2, y + h / 2
            y0, y1 = int(round((cy - half * h) * r)), int(round((cy + half * h) * r))
            x0, x1 = int(round((cx - half * w) * r)), int(round((cx + half * w) * r))
            sl = np.s_[y0:y1, x0:x1]
            ok = valid[sl] & (F[sl] > 0)
            n = int(ok.sum())
            row = {"patch_id": p["id"], "level": p["level"], "x_mm": round(cx, 4), "y_mm": round(cy, 4), "n_px": n}
            if "coverage" in p:
                row["coverage"] = p["coverage"]
            if n < 10:
                row.update(L=float("nan"), L_mad=float("nan"))
            else:
                rel = np.clip(Y[sl][ok] / F[sl][ok], 0, None)
                Lpx = color.y_to_lstar(rel)
                # A dithered patch is a mix of dots and bare wood: what the eye sees is the
                # *average reflected light*, not the median pixel.
                L = float(color.y_to_lstar(rel.mean())) if "coverage" in p else float(np.median(Lpx))
                row.update(L=L, L_mad=float(1.4826 * np.median(np.abs(Lpx - np.median(Lpx)))))
            res.patches.append(row)
        results.append(res)
    return results


def _check(res: CouponResult, layout: dict) -> None:
    w = res.warnings
    if res.qr is not None and not res.qr_hash_ok:
        w.append(
            f"QR says layout {res.qr.get('layout_hash')} coupon {res.qr.get('index')}, "
            f"but the layout file is {layout['layout_hash']}: wrong layout file?"
        )
    reproj_mm = res.reproj_rms_px / max(res.px_per_mm_photo, 1e-9)  # resolution-independent
    if reproj_mm > 0.25:
        w.append(f"markers disagree by {reproj_mm:.2f} mm (RMS): lens distortion or a warped sheet?")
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
        w.append(f"lighting varies {res.flat.range_ratio:.2f}x across the sheet: use more even light")
    if res.px_per_mm_photo < 4:
        w.append(f"only {res.px_per_mm_photo:.1f} photo px per mm: get closer or use a higher resolution")
    if res.align_score is not None and res.align_score < ALIGN_MIN_SCORE:
        w.append(f"block #{res.index} couldn't be located by its pattern: measured where the markers put it")
    elif np.hypot(*res.shift_mm) > 1.0:
        w.append(
            f"block #{res.index} found {np.hypot(*res.shift_mm):.1f} mm from where the markers put it "
            "(a smudged or missing marker, or a sheet that isn't flat); measured where it was found"
        )
    bad = [p["patch_id"] for p in res.patches if not np.isfinite(p["L"])]
    if bad:
        w.append(f"{len(bad)} patch(es) not measurable (outside the photo?)")


def measure_image(
    img: np.ndarray,
    layout: dict,
    *,
    r: float = 20.0,
    sample_frac: float = 0.45,
    flat_degree: int = 2,
    coupons: list[int] | None = None,
) -> tuple[list[CouponResult], dict[int, np.ndarray]]:
    """Measure every block (coupon) of ``layout``'s sheet if the sheet is in ``img``."""
    for k in coupons or []:
        coupon_by_index(layout, k)  # raises if absent
    frame_ids = {m["id"] for m in layout["frame"]["markers"]}
    markers = detect_markers(to_uint8(img), frame_ids)
    found = sheet_homography(markers, layout)
    if found is None:
        return [], markers
    H, n_mk, rms = found
    lin = to_linear(img)
    clip_mask = img.max(axis=-1) >= np.iinfo(img.dtype).max - (1 if img.dtype == np.uint8 else 64)
    results = measure_sheet(lin, clip_mask, layout, H, r=r, sample_frac=sample_frac, flat_degree=flat_degree)
    for res in results:
        res.n_markers, res.reproj_rms_px = n_mk, rms
        _check(res, layout)
    if coupons is not None:
        results = [res for res in results if res.index in coupons]
    return results, markers


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

PATCH_FIELDS = ["coupon", "speed_mm_s", "power_pct", "lines_per_cm", "patch_id", "level", "coverage",
                "L", "L_mad", "n_px", "x_mm", "y_mm"]
LEVEL_FIELDS = ["coupon", "speed_mm_s", "power_pct", "lines_per_cm", "level", "coverage",
                "L", "L_sd", "L_mad", "n_patches"]


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if not np.isfinite(v) else f"{v:.4f}".rstrip("0").rstrip(".")
    return v


def per_level(res: CouponResult) -> list[dict]:
    """Aggregate repeats: mean L over patches of each level (and coverage, on dither sheets)."""
    rows = []
    kinds = sorted({(p["level"], p.get("coverage")) for p in res.patches}, key=lambda k: (k[0], k[1] or 0))
    for g, cov in kinds:
        ps = [p for p in res.patches if (p["level"], p.get("coverage")) == (g, cov) and np.isfinite(p["L"])]
        if not ps:
            continue
        L = np.array([p["L"] for p in ps])
        rows.append(
            {
                "level": g,
                "coverage": cov,
                "L": float(L.mean()),
                "L_sd": float(L.std(ddof=1)) if len(L) > 1 else float("nan"),
                "L_mad": float(np.sqrt(np.mean([p["L_mad"] ** 2 for p in ps]))),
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
                "reprojection_rms_px": round(r.reproj_rms_px, 3),
                "photo_px_per_mm": round(r.px_per_mm_photo, 2),
                "qr": r.qr,
                "qr_layout_match": r.qr_hash_ok,
                "gap_minus_margin_L": round(r.gap_dL, 3),
                "background_scatter_L": round(r.flat.resid_L, 3),
                "lighting_range_ratio": round(r.flat.range_ratio, 4),
                "clipped_fraction": round(r.clipped_frac, 5),
                "block_shift_mm": [round(r.shift_mm[0], 3), round(r.shift_mm[1], 3)],
                "block_align_score": None if r.align_score is None else round(r.align_score, 3),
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
                markers: dict[int, np.ndarray], sample_frac: float = 0.45) -> str:
    """The photo with detected markers, sheet and block outlines, and sample boxes drawn on."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    over = cv2.cvtColor(to_uint8(img), cv2.COLOR_RGB2BGR).copy()
    sc = max(over.shape[:2]) / 1600
    th = max(1, int(round(2 * sc)))
    for mid, c in markers.items():
        cv2.polylines(over, [c.astype(np.int32)], True, (0, 255, 0), th)
        cv2.putText(over, str(mid), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * sc, (0, 255, 0), th)
    if results:
        H = results[0].H
        W, Hs = layout["sheet_size_mm"]
        cv2.polylines(over, [apply_h(H, [[0, 0], [W, 0], [W, Hs], [0, Hs]]).astype(np.int32)], True, (255, 128, 0), th)
        res0 = results[0]
        tag = "QR ok" if res0.qr_hash_ok else ("QR mismatch" if res0.qr else "no QR")
        org = apply_h(H, [[0, -2]])[0].astype(int)
        cv2.putText(over, tag, tuple(org), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * sc, (255, 0, 255), th + 1)
        bw, bh = layout["block"]["size_mm"]
        half = sample_frac / 2
        for res in results:
            ox, oy = coupon_by_index(layout, res.index)["offset_mm"]
            ox, oy = ox + res.shift_mm[0], oy + res.shift_mm[1]
            outline = [[ox, oy], [ox + bw, oy], [ox + bw, oy + bh], [ox, oy + bh]]
            cv2.polylines(over, [apply_h(H, outline).astype(np.int32)], True, (255, 128, 0), max(1, th // 2))
            for p in layout["block"]["patches"]:
                x, y, w, h = _shift(p["rect"], ox, oy)
                cx, cy = x + w / 2, y + h / 2
                box = [[cx - half * w, cy - half * h], [cx + half * w, cy - half * h],
                       [cx + half * w, cy + half * h], [cx - half * w, cy + half * h]]
                cv2.polylines(over, [apply_h(H, box).astype(np.int32)], True, (0, 220, 255), max(1, th // 2))
    over = cv2.resize(over, (int(over.shape[1] / sc), int(over.shape[0] / sc)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), over)
    return str(path)


def run(image: Path, layout_path: Path, out: Path, debug: Path | None = None, **kw):
    layout = load_layout(layout_path)
    img = load_image(image)
    results, markers = measure_image(img, layout, **kw)
    paths = write_results(results, layout, out, str(image))
    if debug is not None:
        paths["debug"] = write_debug(debug, img, layout, results, markers, kw.get("sample_frac", 0.45))
    return results, markers, paths
