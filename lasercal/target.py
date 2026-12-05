"""Calibration target ("coupon sheet") generation.

A *sheet* is a grid of *coupons*, one per (speed, power) combination you want
to characterise. Every coupon carries the same shuffled grid of gray patches,
so the only thing that differs between coupons is the laser setting you assign
to it in XCS.

Coupon anatomy (all dimensions in design millimetres)::

    +--------------------------------------------+
    | [M0]        #3  200 mm/s  40 %         [M1] |   top strip: markers + label
    |                                            |
    |   ##  ##  ##  ##  ##  ##  ##  ##           |
    |   ##  ##  ##  ##  ##  ##  ##  ##           |   patch grid (embedded bitmap)
    |   ...                                      |
    |                                            |
    | [M3]             [QR]                  [M2] |   bottom strip: markers + QR
    +--------------------------------------------+

* Markers are ArUco ``DICT_4X4_250``. Coupon ``k`` uses IDs ``4k .. 4k+3``
  (TL, TR, BR, BL), so up to 62 coupons fit in one photo and each identifies
  itself and its orientation.
* The QR code carries the coupon index, its laser settings and a hash of the
  layout, so a photo can be matched to its layout file and settings without
  typing anything.
* Patches are 8-bit gray levels ``linspace(0, 255, levels)`` with ``repeats``
  copies each, placed in a seeded random order with no equal levels adjacent,
  so material non-uniformity (grain, focus tilt) does not alias onto any level.
* Gaps inside the grid are pixel value 255 (in-bitmap white). The margins
  outside the grid are *outside the bitmap* and therefore guaranteed unburned.
  Comparing the two at measurement time reveals whether XCS fires the tube at
  all for white pixels.

Outputs
-------
``<name>.svg``          Upload to XCS. Patch grids are embedded PNG bitmaps
                        (engrave in Grayscale mode, one setting per coupon);
                        markers/QR/labels are vector paths in a separate group
                        (engrave as a dark, reliable fill).
``<name>.png``          Whole sheet as one bitmap: preview, or fallback import.
``<name>.layout.json``  Geometry sidecar used by ``lasercal measure``.
"""

from __future__ import annotations

import base64
import hashlib
import io
import itertools
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

LAYOUT_VERSION = 2
ARUCO_DICT_NAME = "DICT_4X4_250"
ARUCO_DICT_ID = cv2.aruco.DICT_4X4_250
MAX_COUPONS = 250 // 4


# --------------------------------------------------------------------------
# Specification
# --------------------------------------------------------------------------


@dataclass
class TargetSpec:
    """Everything that determines the geometry of a coupon sheet."""

    levels: int = 20
    repeats: int = 2
    patch_mm: float = 5.0
    gap_mm: float = 2.0
    marker_mm: float = 7.0
    quiet_mm: float = 2.0
    qr_module_mm: float = 0.5
    qr: bool = True
    label: bool = True
    seed: int = 0
    px_per_mm: float = 10.0
    sheet_gap_mm: float = 4.0
    speeds_mm_s: list[float | None] = field(default_factory=lambda: [None])
    powers_pct: list[float | None] = field(default_factory=lambda: [None])
    lines_per_cm: list[float | None] = field(default_factory=lambda: [None])
    #: Explicit gray values (may be fractional; rendered with TPDF dither).
    #: Overrides ``levels``. Used by verification coupons.
    values: list[float] | None = None
    #: Desired normalised lightness for each entry of ``values`` (verification).
    t_values: list[float] | None = None
    #: Index of the first coupon; marker IDs are 4*index .. 4*index+3.
    first_index: int = 0
    #: Text prepended to every coupon label, e.g. "VERIFY".
    title: str | None = None

    def __post_init__(self) -> None:
        # Accept a single value or a list for each swept setting.
        for name in ("speeds_mm_s", "powers_pct", "lines_per_cm"):
            v = getattr(self, name)
            if v is None or not isinstance(v, (list, tuple)):
                setattr(self, name, [v])
            else:
                setattr(self, name, list(v))

    def gray_values(self) -> np.ndarray:
        if self.values is not None:
            return np.asarray(self.values, dtype=float)
        return patch_levels(self.levels).astype(float)

    def validate(self) -> None:
        if self.values is None and not 2 <= self.levels <= 256:
            raise ValueError("levels must be in [2, 256]")
        if self.values is not None:
            v = np.asarray(self.values, float)
            if len(v) < 2 or v.min() < 0 or v.max() > 255 or len(np.unique(v)) != len(v):
                raise ValueError("values must be >= 2 distinct grays in [0, 255]")
            if self.t_values is not None and len(self.t_values) != len(v):
                raise ValueError("t_values must match values")
        if self.repeats < 1:
            raise ValueError("repeats must be >= 1")
        n = len(self.speeds_mm_s) * len(self.powers_pct) * len(self.lines_per_cm)
        if self.first_index < 0 or self.first_index + n > MAX_COUPONS:
            raise ValueError(
                f"coupon numbers must be 0..{MAX_COUPONS - 1}; this sheet would use "
                f"{self.first_index}..{self.first_index + n - 1}"
            )
        for name in ("patch_mm", "gap_mm", "marker_mm", "quiet_mm", "qr_module_mm", "px_per_mm"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


# --------------------------------------------------------------------------
# Binary module matrices for fiducials
# --------------------------------------------------------------------------


def aruco_modules(marker_id: int) -> np.ndarray:
    """ArUco marker as a boolean matrix (True = burn / black), incl. border."""
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    bits = d.markerSize + 2
    img = cv2.aruco.generateImageMarker(d, marker_id, bits)
    return img == 0


def qr_modules(payload: str) -> np.ndarray:
    """QR code as a boolean matrix (True = black), quiet zone stripped."""
    params = cv2.QRCodeEncoder_Params()
    params.correction_level = cv2.QRCodeEncoder_CORRECT_LEVEL_M
    img = cv2.QRCodeEncoder.create(params).encode(payload)
    black = img == 0
    rows = np.flatnonzero(black.any(axis=1))
    cols = np.flatnonzero(black.any(axis=0))
    return black[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def _qr_payload(index: int, layout_hash: str) -> str:
    """``LC<version>:<coupon index>:<LAYOUT HASH>``.

    Upper-case alphanumeric, so it fits the smallest QR version (21 x 21).
    The settings themselves live in the layout file; the QR only has to say
    which coupon this is and which layout it belongs to.
    """
    return f"LC{LAYOUT_VERSION}:{index}:{layout_hash.upper()}"


def parse_qr_payload(text: str) -> dict:
    """Inverse of the QR payload format. Returns {} if it is not ours."""
    parts = text.strip().split(":")
    if len(parts) != 3 or not parts[0].startswith("LC") or not parts[1].isdigit():
        return {}
    try:
        version = int(parts[0][2:])
    except ValueError:
        return {}
    return {"version": version, "index": int(parts[1]), "layout_hash": parts[2].lower()}


# --------------------------------------------------------------------------
# Patch arrangement
# --------------------------------------------------------------------------


def patch_levels(levels: int) -> np.ndarray:
    """The 8-bit input levels: ``levels`` values evenly spanning 0..255."""
    return np.round(np.linspace(0, 255, levels)).astype(int)


def levels_in_range(levels: int, lo: float, hi: float) -> np.ndarray:
    """``levels`` distinct integer grays evenly spanning [lo, hi], both ends included.

    For zooming in on part of the curve, e.g. the light end with
    ``levels_in_range(20, 230, 255)``.
    """
    lo, hi = int(round(lo)), int(round(hi))
    if not 0 <= lo < hi <= 255:
        raise ValueError("gray range must satisfy 0 <= lo < hi <= 255")
    vals = np.unique(np.round(np.linspace(lo, hi, levels)).astype(int))
    if len(vals) < levels:
        raise ValueError(f"only {hi - lo + 1} distinct grays in {lo}..{hi}; use --levels {hi - lo + 1} or fewer")
    return vals


def grid_shape(n: int) -> tuple[int, int]:
    """(rows, cols) for n patches: near-square, cols >= rows."""
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    return rows, cols


def arrange_levels(levels: int, repeats: int, seed: int, max_tries: int = 2000, vals=None) -> np.ndarray:
    """Seeded shuffled (rows, cols) array of levels; no equal 4-neighbours.

    Spare cells (when levels*repeats is not a full rectangle) are filled with
    additional repeats, cycling through the levels in a shuffled order, so
    every cell carries data.
    """
    vals = patch_levels(levels) if vals is None else np.asarray(vals)
    n = len(vals) * repeats
    rows, cols = grid_shape(n)
    rng = np.random.default_rng(seed)
    extra = rng.permutation(vals)[: rows * cols - n] if rows * cols > n else np.array([], int)
    base = np.concatenate([np.repeat(vals, repeats), np.resize(extra, rows * cols - n)])

    best, best_bad = None, None
    for _ in range(max_tries):
        g = rng.permutation(base).reshape(rows, cols)
        bad = int((g[:, 1:] == g[:, :-1]).sum() + (g[1:, :] == g[:-1, :]).sum())
        if best_bad is None or bad < best_bad:
            best, best_bad = g, bad
        if bad == 0:
            break
    return best


# --------------------------------------------------------------------------
# Text as vector paths (no font dependency in XCS)
# --------------------------------------------------------------------------


def text_polygons(text: str, height_mm: float) -> tuple[list[np.ndarray], float]:
    """Glyph outlines for ``text`` with cap height ~``height_mm``.

    Returns (polygons in mm with y pointing *down*, origin at top-left of the
    text box; text width in mm). Fill with the even-odd rule.
    """
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    prop = FontProperties(family="DejaVu Sans", weight="bold")
    tp = TextPath((0, 0), text, size=1.0, prop=prop)
    ref = TextPath((0, 0), "H", size=1.0, prop=prop).get_extents()
    scale = height_mm / ref.height
    polys = [p * scale for p in tp.to_polygons(closed_only=True)]
    ext = tp.get_extents()
    top = ref.y1 * scale
    out = [np.column_stack([p[:, 0] - ext.x0 * scale, top - p[:, 1]]) for p in polys]
    return out, ext.width * scale


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------


def _rect(x, y, w, h) -> list[float]:
    return [round(float(x), 4), round(float(y), 4), round(float(w), 4), round(float(h), 4)]


def coupon_geometry(spec: TargetSpec, qr_size_modules: int) -> dict:
    """Coupon-local geometry (mm) shared by every coupon on the sheet."""
    vals = spec.gray_values()
    grid = arrange_levels(len(vals), spec.repeats, spec.seed, vals=None if spec.values is None else vals)
    t_of = dict(zip(vals.tolist(), spec.t_values)) if spec.t_values is not None else None
    rows, cols = grid.shape
    P, G, M, Q = spec.patch_mm, spec.gap_mm, spec.marker_mm, spec.quiet_mm
    grid_w = cols * P + (cols - 1) * G
    grid_h = rows * P + (rows - 1) * G
    qr_mm = qr_size_modules * spec.qr_module_mm if spec.qr else 0.0
    bottom_h = max(M, qr_mm)

    inner_w = max(grid_w, 2 * M + 2 * Q + qr_mm + 2 * Q)
    W = inner_w + 2 * Q
    H = Q + M + Q + grid_h + Q + bottom_h + Q

    gx = Q + (inner_w - grid_w) / 2
    gy = Q + M + Q
    by = gy + grid_h + Q  # bottom strip top

    markers = []
    for corner, (mx, my) in enumerate(
        [(Q, Q), (W - Q - M, Q), (W - Q - M, by + (bottom_h - M) / 2), (Q, by + (bottom_h - M) / 2)]
    ):
        markers.append(
            {
                "corner": ["TL", "TR", "BR", "BL"][corner],
                "rect": _rect(mx, my, M, M),
                # OpenCV corner order: TL, TR, BR, BL of the black square.
                "corners_mm": [[mx, my], [mx + M, my], [mx + M, my + M], [mx, my + M]],
            }
        )

    patches = []
    pid = 0
    for r in range(rows):
        for c in range(cols):
            x = gx + c * (P + G)
            y = gy + r * (P + G)
            v = float(grid[r, c])
            patches.append(
                {
                    "id": pid,
                    "level": int(v) if v.is_integer() else round(v, 3),
                    "row": r,
                    "col": c,
                    "rect": _rect(x, y, P, P),
                    "center_mm": [round(x + P / 2, 4), round(y + P / 2, 4)],
                    **({"t": round(float(t_of[v]), 6)} if t_of is not None else {}),
                }
            )
            pid += 1

    geom = {
        "size_mm": [round(W, 4), round(H, 4)],
        "grid_rect": _rect(gx, gy, grid_w, grid_h),
        "grid_shape": [rows, cols],
        "markers": markers,
        "patches": patches,
        "label_rect": _rect(Q + M + Q, Q, W - 2 * (2 * Q + M), M) if spec.label else None,
        "qr_rect": _rect((W - qr_mm) / 2, by + (bottom_h - qr_mm) / 2, qr_mm, qr_mm) if spec.qr else None,
    }
    return geom


def build_layout(spec: TargetSpec, extra: dict | None = None) -> dict:
    """Full sheet layout: shared coupon geometry + per-coupon placement/settings."""
    spec.validate()
    # QR size depends on payload length; use a representative payload to size it.
    probe = _qr_payload(MAX_COUPONS, "F" * 8)
    qr_n = qr_modules(probe).shape[0] if spec.qr else 0
    geom = coupon_geometry(spec, qr_n)
    W, H = geom["size_mm"]

    # One column per speed; one row per (power, lines/cm) combination.
    rows = list(itertools.product(spec.powers_pct, spec.lines_per_cm))
    settings = [(pw, lpc, sp) for pw, lpc in rows for sp in spec.speeds_mm_s]
    n_rows, n_cols = len(rows), len(spec.speeds_mm_s)
    coupons = []
    for j, (power, lpc, speed) in enumerate(settings):
        r, c = divmod(j, n_cols)
        k = spec.first_index + j
        coupons.append(
            {
                "index": k,
                "offset_mm": [round(c * (W + spec.sheet_gap_mm), 4), round(r * (H + spec.sheet_gap_mm), 4)],
                "marker_ids": [4 * k + i for i in range(4)],
                **({"title": spec.title} if spec.title else {}),
                "settings": {"speed_mm_s": speed, "power_pct": power, "lines_per_cm": lpc},
            }
        )

    sheet_w = n_cols * W + (n_cols - 1) * spec.sheet_gap_mm
    sheet_h = n_rows * H + (n_rows - 1) * spec.sheet_gap_mm
    layout = {
        "layout_version": LAYOUT_VERSION,
        "aruco_dict": ARUCO_DICT_NAME,
        "spec": asdict(spec),
        "sheet_size_mm": [round(sheet_w, 4), round(sheet_h, 4)],
        "coupon": geom,
        "coupons": coupons,
        **(extra or {}),
    }
    layout["layout_hash"] = layout_hash(layout)
    for cp in coupons:
        cp["qr_payload"] = _qr_payload(cp["index"], layout["layout_hash"])
    return layout


def layout_hash(layout: dict) -> str:
    """Short, stable hash of the geometry (not of the hash field itself)."""
    core = {k: v for k, v in layout.items() if k != "layout_hash"}
    core = json.loads(json.dumps(core))
    for cp in core.get("coupons", []):
        cp.pop("qr_payload", None)
    blob = json.dumps(core, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:8]


def coupon_label_lines(cp: dict) -> list[str]:
    """Label as (up to) two lines: "#3  200 mm/s" / "60%  100 L/cm"."""
    s = cp["settings"]
    first = ([title] if (title := cp.get("title")) else []) + [f"#{cp['index']}"]
    if s["speed_mm_s"] is not None:
        first.append(f"{s['speed_mm_s']:g} mm/s")
    second = []
    if s["power_pct"] is not None:
        second.append(f"{s['power_pct']:g}%")
    if s.get("lines_per_cm") is not None:
        second.append(f"{s['lines_per_cm']:g} L/cm")
    return ["  ".join(first)] + (["  ".join(second)] if second else [])


def coupon_label(cp: dict) -> str:
    """One-line label, for printing."""
    return "  ".join(coupon_label_lines(cp))


# --------------------------------------------------------------------------
# Vector shapes (shared by SVG and raster renderers)
# --------------------------------------------------------------------------


def _module_rects(mat: np.ndarray, x0: float, y0: float, cell: float) -> list[tuple[float, float, float, float]]:
    """Merge horizontal runs of True modules into rectangles (x, y, w, h)."""
    rects = []
    for r, row in enumerate(mat):
        c = 0
        n = len(row)
        while c < n:
            if row[c]:
                start = c
                while c < n and row[c]:
                    c += 1
                rects.append((x0 + start * cell, y0 + r * cell, (c - start) * cell, cell))
            else:
                c += 1
    return rects


def fiducial_shapes(layout: dict, cp: dict) -> tuple[list, list]:
    """(rects, polygons) in *sheet* mm for one coupon's markers, QR and label."""
    geom = layout["coupon"]
    ox, oy = cp["offset_mm"]
    rects: list = []
    polys: list = []
    for m, mid in zip(geom["markers"], cp["marker_ids"]):
        mat = aruco_modules(mid)
        x, y, w, _ = m["rect"]
        rects += _module_rects(mat, ox + x, oy + y, w / mat.shape[0])
    if geom["qr_rect"] is not None:
        mat = qr_modules(cp["qr_payload"])
        x, y, w, _ = geom["qr_rect"]
        cell = w / max(mat.shape[0], 1)
        # Payload may be shorter than the probe used for sizing: centre it.
        pad = (w - mat.shape[0] * cell) / 2
        rects += _module_rects(mat, ox + x + pad, oy + y + pad, cell)
    if geom["label_rect"] is not None:
        x, y, w, h = geom["label_rect"]
        lines = coupon_label_lines(cp)
        n = len(lines)
        th = min(0.45 * h, 0.85 * h / (n + 0.6 * (n - 1)))  # cap height; 0.6 th between lines
        rendered = [text_polygons(t, th) for t in lines]
        widest = max(tw for _, tw in rendered)
        s = min(1.0, w / widest) if widest > 0 else 1.0
        block = (n + 0.6 * (n - 1)) * th * s
        ty = oy + y + (h - block) / 2
        for tpolys, tw in rendered:
            tx = ox + x + (w - tw * s) / 2
            polys += [np.column_stack([tx + p[:, 0] * s, ty + p[:, 1] * s]) for p in tpolys]
            ty += 1.6 * th * s
    return rects, polys


# --------------------------------------------------------------------------
# Raster rendering
# --------------------------------------------------------------------------


def _px(v: float, ppm: float) -> int:
    return int(round(v * ppm))


def patch_pixels(level: float, shape: tuple[int, int], seed: int, patch_id: int) -> np.ndarray | int:
    """Pixel values for one patch. Integer levels are flat; fractional levels get
    seeded TPDF dither (two +/-0.5 LSB uniforms), so the patch *average* hits the
    fractional gray exactly in expectation."""
    if float(level).is_integer():
        return int(level)
    rng = np.random.default_rng([seed, patch_id])
    d = rng.random(shape) + rng.random(shape) - 1.0
    return np.clip(np.round(level + d), 0, 255).astype(np.uint8)


def render_patch_bitmap(layout: dict) -> np.ndarray:
    """The patch grid of one coupon as uint8 (gaps = 255), at spec px/mm."""
    geom = layout["coupon"]
    ppm = layout["spec"]["px_per_mm"]
    gx, gy, gw, gh = geom["grid_rect"]
    img = np.full((_px(gh, ppm), _px(gw, ppm)), 255, np.uint8)
    for p in geom["patches"]:
        x, y, w, h = p["rect"]
        x0, y0 = _px(x - gx, ppm), _px(y - gy, ppm)
        x1, y1 = _px(x - gx + w, ppm), _px(y - gy + h, ppm)
        img[y0:y1, x0:x1] = patch_pixels(p["level"], (y1 - y0, x1 - x0), layout["spec"]["seed"], p["id"])
    return img


def render_sheet(
    layout: dict, px_per_mm: float | None = None, patches: bool = True, fiducials: bool = True
) -> np.ndarray:
    """Whole sheet as a uint8 grayscale image (patches and/or fiducials)."""
    ppm = px_per_mm or layout["spec"]["px_per_mm"]
    sw, sh = layout["sheet_size_mm"]
    img = np.full((_px(sh, ppm), _px(sw, ppm)), 255, np.uint8)
    geom = layout["coupon"]
    for cp in layout["coupons"]:
        ox, oy = cp["offset_mm"]
        if patches:
            for p in geom["patches"]:
                x, y, w, h = p["rect"]
                sl = np.s_[_px(oy + y, ppm) : _px(oy + y + h, ppm), _px(ox + x, ppm) : _px(ox + x + w, ppm)]
                img[sl] = patch_pixels(p["level"], img[sl].shape, layout["spec"]["seed"], p["id"])
        if not fiducials:
            continue
        rects, polys = fiducial_shapes(layout, cp)
        for x, y, w, h in rects:
            img[_px(y, ppm) : _px(y + h, ppm), _px(x, ppm) : _px(x + w, ppm)] = 0
        if polys:
            pts = [np.round(p * ppm * 16).astype(np.int32) for p in polys]
            cv2.fillPoly(img, pts, 0, lineType=cv2.LINE_AA, shift=4)
    return img


def save_png(path: Path, img: np.ndarray, px_per_mm: float) -> None:
    dpi = 25.4 * px_per_mm
    Image.fromarray(img, mode="L").save(path, dpi=(dpi, dpi))


# --------------------------------------------------------------------------
# SVG
# --------------------------------------------------------------------------


def _fmt(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".")


def _rects_to_path(rects) -> str:
    return "".join(f"M{_fmt(x)} {_fmt(y)}h{_fmt(w)}v{_fmt(h)}h{_fmt(-w)}z" for x, y, w, h in rects)


def _polys_to_path(polys) -> str:
    out = []
    for p in polys:
        out.append("M" + "L".join(f"{_fmt(x)} {_fmt(y)}" for x, y in p) + "z")
    return "".join(out)


def render_svg(layout: dict) -> str:
    """SVG in mm units: embedded grayscale bitmaps + vector fiducials."""
    sw, sh = layout["sheet_size_mm"]
    ppm = layout["spec"]["px_per_mm"]
    bmp = render_patch_bitmap(layout)
    buf = io.BytesIO()
    Image.fromarray(bmp, mode="L").save(buf, format="PNG", dpi=(25.4 * ppm, 25.4 * ppm))
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    bw, bh = bmp.shape[1] / ppm, bmp.shape[0] / ppm
    gx, gy, _, _ = layout["coupon"]["grid_rect"]

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{_fmt(sw)}mm" height="{_fmt(sh)}mm" viewBox="0 0 {_fmt(sw)} {_fmt(sh)}">',
        f"<!-- lasercal layout {layout['layout_hash']}: engrave 'patches-*' images in Grayscale mode "
        f"(one setting per coupon, see labels); engrave 'fiducials' as a dark vector fill. "
        f"Do not rescale coupons independently. -->",
    ]
    for cp in layout["coupons"]:
        ox, oy = cp["offset_mm"]
        lines.append(
            f'<image id="patches-{cp["index"]}" x="{_fmt(ox + gx)}" y="{_fmt(oy + gy)}" '
            f'width="{_fmt(bw)}" height="{_fmt(bh)}" preserveAspectRatio="none" '
            f'style="image-rendering:pixelated" href="data:image/png;base64,{b64}" '
            f'xlink:href="data:image/png;base64,{b64}"/>'
        )
    lines.append('<g id="fiducials" fill="#000000" stroke="none">')
    for cp in layout["coupons"]:
        rects, polys = fiducial_shapes(layout, cp)
        lines.append(f'<path id="fiducials-{cp["index"]}" d="{_rects_to_path(rects)}"/>')
        if polys:
            lines.append(f'<path id="label-{cp["index"]}" fill-rule="evenodd" d="{_polys_to_path(polys)}"/>')
    lines.append("</g>")
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Top level
# --------------------------------------------------------------------------


def write_target(spec: TargetSpec, out: Path, extra: dict | None = None) -> dict:
    """Write ``out`` (.svg), the PNG preview and the layout sidecar.

    ``out`` may be given with or without extension; outputs are
    ``<stem>.svg``, ``<stem>.png`` and ``<stem>.layout.json``.
    """
    out = Path(out)
    stem = out.with_suffix("") if out.suffix.lower() in {".svg", ".png"} else out
    layout = build_layout(spec, extra)
    paths = {
        "svg": stem.with_suffix(".svg"),
        "png": stem.with_suffix(".png"),
        "layout": stem.with_name(stem.name + ".layout.json"),
    }
    paths["svg"].parent.mkdir(parents=True, exist_ok=True)
    paths["svg"].write_text(render_svg(layout))
    save_png(paths["png"], render_sheet(layout), spec.px_per_mm)
    paths["layout"].write_text(json.dumps(layout, indent=1))
    layout["_paths"] = {k: str(v) for k, v in paths.items()}
    return layout


def load_layout(path: Path) -> dict:
    layout = json.loads(Path(path).read_text())
    if layout.get("layout_version") != LAYOUT_VERSION:
        raise ValueError(f"unsupported layout version {layout.get('layout_version')}")
    return layout
