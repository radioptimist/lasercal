"""Calibration target ("coupon sheet") generation.

A *sheet* holds one *block* of gray patches per laser setting you want to
characterise, inside one shared *frame*. Every block carries the same
shuffled arrangement of levels, so the only thing that differs between blocks
is the setting you assign to it in XCS.

Sheet anatomy (design millimetres)::

    +-----------------------------------------------+
    | [M0]             [QR]                    [M1] |   top strip: markers + QR
    |                                               |
    |  10 ## ## ##     11 ## ## ##     12 ## ## ##  |   one block per setting
    |  ## ## ## ##     ## ## ## ##     ## ## ## ##  |   (embedded bitmaps; the
    |  ## ## ## ##     ## ## ## ##     ## ## ## ##  |   number is engraved in the
    |                                               |   block's top-left cell)
    |  13 ## ## ##     14 ## ## ##     15 ## ## ##  |
    |  ...                                          |
    | [M3]                                     [M2] |   bottom strip: markers
    +-----------------------------------------------+

* One set of markers and one QR code per *sheet*, not per setting: most of
  the material goes into patches. Markers are ArUco ``DICT_4X4_250``; a sheet
  whose first block is number ``k`` uses IDs ``4k .. 4k+3`` (TL, TR, BR, BL),
  so sheets with different first numbers can share one photo.
* Blocks are laid out with one column per speed and one row per
  (power, lines/cm) combination. Each block's number (``10``, ``11``...) is
  engraved small in its top-left cell; the command prints the settings legend.
* Levels are 8-bit grays, ``linspace(0, 255, levels)`` by default, each
  repeated ``repeats`` times (default once), in a seeded random order with no
  equal levels adjacent, so wood grain or focus tilt cannot alias onto a level.
* Gaps inside a block are pixel value 255 (in-bitmap white). The margins
  between and around blocks are *outside the bitmaps* and therefore guaranteed
  unburned. Comparing the two reveals whether XCS fires on white pixels.

Outputs
-------
``<name>.svg``          Upload to XCS. Each block is an embedded PNG bitmap
                        (``patches-N``: engrave in Grayscale mode with setting
                        N); markers/QR/numbers are vector paths in a separate
                        group (engrave as a dark fill).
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

LAYOUT_VERSION = 3
#: Default dot coverages for a dither test sheet.
DITHER_COVERAGES = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0]
#: Default coverages for the dither ladder on a calibration sheet: fine steps near
#: bare wood, where the ladder fills the light gap. On maple at 32 mm/s the dots
#: merged above ~65%, so the ladder stops there (plus the solid patch).
LADDER_COVERAGES = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 1.0]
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
    repeats: int = 1
    patch_mm: float = 4.0
    gap_mm: float = 1.5
    marker_mm: float = 7.0
    quiet_mm: float = 2.0
    qr_module_mm: float = 0.5
    qr: bool = True
    label: bool = True
    seed: int = 0
    px_per_mm: float = 10.0
    sheet_gap_mm: float = 3.0  # unburned space between blocks
    speeds_mm_s: list[float | None] = field(default_factory=lambda: [None])
    powers_pct: list[float | None] = field(default_factory=lambda: [None])
    lines_per_cm: list[float | None] = field(default_factory=lambda: [None])
    #: Explicit gray values (may be fractional; rendered with TPDF dither).
    #: Overrides ``levels``. Used by verification coupons.
    values: list[float] | None = None
    #: Desired normalised lightness for each entry of ``values`` (verification).
    t_values: list[float] | None = None
    #: Number of the first block; the sheet's marker IDs are 4*first .. 4*first+3.
    first_index: int = 0
    #: Dither test sheet: dot grays to mix with bare pixels (e.g. [240, 0]).
    dither_dots: list[float] | None = None
    #: Fractions of dot pixels to test (0 = all bare, 1 = solid dot gray).
    dither_coverages: list[float] | None = None
    #: Calibration sheet with a dither ladder: the gray levels *and* the dither
    #: patches of ``dither_dots`` share each block (otherwise a dither-only test sheet).
    dither_with_levels: bool = False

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
        if self.dither_with_levels and not self.dither_dots:
            raise ValueError("a dither ladder needs a dot gray")
        if self.dither_dots is not None:
            if not self.dither_dots or min(self.dither_dots) < 0 or max(self.dither_dots) >= 255:
                raise ValueError("dither dot grays must be in 0..254")
            cov = self.dither_coverages or DITHER_COVERAGES
            if min(cov) < 0 or max(cov) > 1:
                raise ValueError("dither coverages must be fractions between 0 and 1")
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


def arrange_levels(
    levels: int, repeats: int, seed: int, max_tries: int = 2000, vals=None, reserve_first: bool = False
) -> np.ndarray:
    """Seeded shuffled (rows, cols) array of levels; no equal 4-neighbours.

    With ``reserve_first`` the top-left cell is kept free (value -1) for the
    block's engraved number. Spare cells (when the patches do not fill a full
    rectangle) get additional repeats, cycling through the levels in a
    shuffled order, so every other cell carries data.
    """
    vals = patch_levels(levels) if vals is None else np.asarray(vals)
    n = len(vals) * repeats
    rows, cols = grid_shape(n + int(reserve_first))
    free = rows * cols - int(reserve_first)
    rng = np.random.default_rng(seed)
    extra = rng.permutation(vals)[: free - n] if free > n else np.array([], int)
    base = np.concatenate([np.repeat(vals, repeats), np.resize(extra, free - n)]).astype(float)

    best, best_bad = None, None
    for _ in range(max_tries):
        flat = rng.permutation(base)
        if reserve_first:
            flat = np.concatenate([[-1.0], flat])
        g = flat.reshape(rows, cols)
        same_h = (g[:, 1:] == g[:, :-1]) & (g[:, 1:] >= 0)
        same_v = (g[1:, :] == g[:-1, :]) & (g[1:, :] >= 0)
        bad = int(same_h.sum() + same_v.sum())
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


def dither_items(spec: TargetSpec) -> list[tuple[float, float]]:
    """(dot gray, coverage) for every dither patch kind.

    The endpoints are always there, whatever coverages were asked for: one
    all-bare patch (255, 0) and, for each dot gray, its solid patch (coverage 1).
    """
    default = LADDER_COVERAGES if spec.dither_with_levels else DITHER_COVERAGES
    cov = sorted(set(spec.dither_coverages or default) | {1.0})
    items = [(255.0, 0.0)]
    items += [(float(d), float(c)) for d in spec.dither_dots for c in cov if c > 0]
    return items


def block_geometry(spec: TargetSpec) -> dict:
    """Block-local geometry (mm), shared by every block on the sheet."""
    if spec.dither_dots:
        # Patches are (gray, coverage) pairs: arrange their indices. Coverage None
        # is an ordinary flat gray level (calibration sheet with a dither ladder).
        items = dither_items(spec)
        if spec.dither_with_levels:
            items = [(float(g), None) for g in spec.gray_values()] + items
        vals = np.arange(len(items), dtype=float)
        grid = arrange_levels(len(items), spec.repeats, spec.seed, vals=vals, reserve_first=spec.label)
        t_of = None
    else:
        items = None
        vals = spec.gray_values()
        grid = arrange_levels(len(vals), spec.repeats, spec.seed, vals=None if spec.values is None else vals,
                              reserve_first=spec.label)
        t_of = dict(zip(vals.tolist(), spec.t_values)) if spec.t_values is not None else None
    rows, cols = grid.shape
    P, G = spec.patch_mm, spec.gap_mm
    patches = []
    for r in range(rows):
        for c in range(cols):
            v = float(grid[r, c])
            if v < 0:
                continue  # the number cell
            x, y = c * (P + G), r * (P + G)
            if items is not None:
                dot, cov = items[int(v)]
                v = dot
            patches.append(
                {
                    "id": len(patches),
                    "level": int(v) if v.is_integer() else round(v, 3),
                    **({"coverage": cov} if items is not None and cov is not None else {}),
                    "row": r,
                    "col": c,
                    "rect": _rect(x, y, P, P),
                    "center_mm": [round(x + P / 2, 4), round(y + P / 2, 4)],
                    **({"t": round(float(t_of[v]), 6)} if t_of is not None else {}),
                }
            )
    return {
        "size_mm": [round(cols * P + (cols - 1) * G, 4), round(rows * P + (rows - 1) * G, 4)],
        "grid_shape": [rows, cols],
        "patches": patches,
        "number_rect": _rect(0, 0, P, P) if spec.label else None,
    }


def build_layout(spec: TargetSpec, extra: dict | None = None) -> dict:
    """Full sheet layout: frame (markers, QR) + one block per setting."""
    spec.validate()
    block = block_geometry(spec)
    bw, bh = block["size_mm"]
    M, Q, BG = spec.marker_mm, spec.quiet_mm, spec.sheet_gap_mm
    # QR size depends on payload length; use a representative payload to size it.
    qr_mm = qr_modules(_qr_payload(MAX_COUPONS, "F" * 8)).shape[0] * spec.qr_module_mm if spec.qr else 0.0

    # One column per speed; one row per (power, lines/cm) combination.
    rows = list(itertools.product(spec.powers_pct, spec.lines_per_cm))
    settings = [(pw, lpc, sp) for pw, lpc in rows for sp in spec.speeds_mm_s]
    n_rows, n_cols = len(rows), len(spec.speeds_mm_s)
    area_w = n_cols * bw + (n_cols - 1) * BG
    area_h = n_rows * bh + (n_rows - 1) * BG

    top_h = max(M, qr_mm)
    inner_w = max(area_w, 2 * M + 4 * Q + qr_mm)
    W = inner_w + 2 * Q
    H = Q + top_h + Q + area_h + Q + M + Q
    ax, ay = Q + (inner_w - area_w) / 2, Q + top_h + Q

    first = spec.first_index
    markers = []
    for corner, (mx, my) in enumerate([(Q, Q), (W - Q - M, Q), (W - Q - M, H - Q - M), (Q, H - Q - M)]):
        markers.append(
            {
                "corner": ["TL", "TR", "BR", "BL"][corner],
                "id": 4 * first + corner,
                "rect": _rect(mx, my, M, M),
                # OpenCV corner order: TL, TR, BR, BL of the black square.
                "corners_mm": [[mx, my], [mx + M, my], [mx + M, my + M], [mx, my + M]],
            }
        )
    frame = {
        "markers": markers,
        "qr_rect": _rect((W - qr_mm) / 2, Q + (top_h - qr_mm) / 2, qr_mm, qr_mm) if spec.qr else None,
    }

    coupons = []
    for j, (power, lpc, speed) in enumerate(settings):
        r, c = divmod(j, n_cols)
        coupons.append(
            {
                "index": first + j,
                "offset_mm": [round(ax + c * (bw + BG), 4), round(ay + r * (bh + BG), 4)],
                "settings": {"speed_mm_s": speed, "power_pct": power, "lines_per_cm": lpc},
            }
        )

    layout = {
        "layout_version": LAYOUT_VERSION,
        "aruco_dict": ARUCO_DICT_NAME,
        # Dither fields only appear when used, so older layouts keep their IDs.
        "spec": {k: v for k, v in asdict(spec).items()
                 if not (k in ("dither_dots", "dither_coverages") and v is None)
                 and not (k == "dither_with_levels" and not v)},
        "sheet_size_mm": [round(W, 4), round(H, 4)],
        "frame": frame,
        "block": block,
        "coupons": coupons,
        **(extra or {}),
    }
    layout["layout_hash"] = layout_hash(layout)
    if spec.qr:
        frame["qr_payload"] = _qr_payload(first, layout["layout_hash"])
    return layout


def layout_hash(layout: dict) -> str:
    """Short, stable hash of the geometry (not of the hash field itself)."""
    core = {k: v for k, v in layout.items() if k != "layout_hash"}
    core = json.loads(json.dumps(core))
    core.get("frame", {}).pop("qr_payload", None)
    blob = json.dumps(core, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:8]


def coupon_label(cp: dict) -> str:
    """One-line legend entry, for printing: "#10  64 mm/s  60%  100 L/cm"."""
    s = cp["settings"]
    parts = [f"#{cp['index']}"]
    if s["speed_mm_s"] is not None:
        parts.append(f"{s['speed_mm_s']:g} mm/s")
    if s["power_pct"] is not None:
        parts.append(f"{s['power_pct']:g}%")
    if s.get("lines_per_cm") is not None:
        parts.append(f"{s['lines_per_cm']:g} L/cm")
    return "  ".join(parts)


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


def fiducial_shapes(layout: dict) -> tuple[list, list]:
    """(rects, polygons) in sheet mm: frame markers, QR code and block numbers."""
    frame, block = layout["frame"], layout["block"]
    rects: list = []
    polys: list = []
    for m in frame["markers"]:
        mat = aruco_modules(m["id"])
        x, y, w, _ = m["rect"]
        rects += _module_rects(mat, x, y, w / mat.shape[0])
    if frame.get("qr_rect"):
        mat = qr_modules(frame["qr_payload"])
        x, y, w, _ = frame["qr_rect"]
        rects += _module_rects(mat, x, y, w / mat.shape[0])
    if block.get("number_rect"):
        nx, ny, nw, nh = block["number_rect"]
        for cp in layout["coupons"]:
            ox, oy = cp["offset_mm"]
            th = 0.55 * nh
            tpolys, tw = text_polygons(str(cp["index"]), th)
            s = min(1.0, 0.9 * nw / tw) if tw > 0 else 1.0
            tx = ox + nx + (nw - tw * s) / 2
            ty = oy + ny + (nh - th * s) / 2
            polys += [np.column_stack([tx + p[:, 0] * s, ty + p[:, 1] * s]) for p in tpolys]
    return rects, polys


# --------------------------------------------------------------------------
# Raster rendering
# --------------------------------------------------------------------------


def _px(v: float, ppm: float) -> int:
    return int(round(v * ppm))


def error_diffusion_mask(coverage: float, shape: tuple[int, int]) -> np.ndarray:
    """Boolean mask with ``coverage`` of the pixels set, laid out by serpentine
    Floyd-Steinberg error diffusion (deterministic, evenly spread dots)."""
    h, w = shape
    err = np.full((h + 1, w + 2), 0.0)
    out = np.zeros((h, w), bool)
    for y in range(h):
        xs = range(w) if y % 2 == 0 else range(w - 1, -1, -1)
        step = 1 if y % 2 == 0 else -1
        for x in xs:
            v = coverage + err[y, x + 1]
            on = v >= 0.5
            out[y, x] = on
            e = v - (1.0 if on else 0.0)
            err[y, x + 1 + step] += e * 7 / 16
            err[y + 1, x + 1 - step] += e * 3 / 16
            err[y + 1, x + 1] += e * 5 / 16
            err[y + 1, x + 1 + step] += e * 1 / 16
    return out


def patch_pixels(level: float, shape: tuple[int, int], seed: int, patch_id: int,
                 coverage: float | None = None) -> np.ndarray | int:
    """Pixel values for one patch. Integer levels are flat; fractional levels get
    seeded TPDF dither (two +/-0.5 LSB uniforms), so the patch *average* hits the
    fractional gray exactly in expectation. With ``coverage`` (dither test
    sheets), that fraction of pixels is ``level`` and the rest bare (255)."""
    if coverage is not None:
        if coverage <= 0:
            return 255
        if coverage >= 1:
            return int(level)
        return np.where(error_diffusion_mask(coverage, shape), int(level), 255).astype(np.uint8)
    if float(level).is_integer():
        return int(level)
    rng = np.random.default_rng([seed, patch_id])
    d = rng.random(shape) + rng.random(shape) - 1.0
    return np.clip(np.round(level + d), 0, 255).astype(np.uint8)


def render_patch_bitmap(layout: dict) -> np.ndarray:
    """One block's patches as uint8 (gaps and number cell = 255), at spec px/mm."""
    block = layout["block"]
    ppm = layout["spec"]["px_per_mm"]
    bw, bh = block["size_mm"]
    img = np.full((_px(bh, ppm), _px(bw, ppm)), 255, np.uint8)
    for p in block["patches"]:
        x, y, w, h = p["rect"]
        x0, y0, x1, y1 = _px(x, ppm), _px(y, ppm), _px(x + w, ppm), _px(y + h, ppm)
        img[y0:y1, x0:x1] = patch_pixels(p["level"], (y1 - y0, x1 - x0), layout["spec"]["seed"], p["id"],
                                         p.get("coverage"))
    return img


def render_sheet(
    layout: dict, px_per_mm: float | None = None, patches: bool = True, fiducials: bool = True
) -> np.ndarray:
    """Whole sheet as a uint8 grayscale image (patches and/or fiducials)."""
    ppm = px_per_mm or layout["spec"]["px_per_mm"]
    sw, sh = layout["sheet_size_mm"]
    img = np.full((_px(sh, ppm), _px(sw, ppm)), 255, np.uint8)
    if patches:
        for cp in layout["coupons"]:
            ox, oy = cp["offset_mm"]
            for p in layout["block"]["patches"]:
                x, y, w, h = p["rect"]
                sl = np.s_[_px(oy + y, ppm) : _px(oy + y + h, ppm), _px(ox + x, ppm) : _px(ox + x + w, ppm)]
                img[sl] = patch_pixels(p["level"], img[sl].shape, layout["spec"]["seed"], p["id"], p.get("coverage"))
    if fiducials:
        rects, polys = fiducial_shapes(layout)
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

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{_fmt(sw)}mm" height="{_fmt(sh)}mm" viewBox="0 0 {_fmt(sw)} {_fmt(sh)}">',
        f"<!-- lasercal layout {layout['layout_hash']}: engrave 'patches-*' images in Grayscale mode "
        f"(patches-N gets setting N from the printed legend); engrave 'fiducials' as a dark vector fill. "
        f"Do not rescale blocks independently. -->",
    ]
    for cp in layout["coupons"]:
        ox, oy = cp["offset_mm"]
        lines.append(
            f'<image id="patches-{cp["index"]}" x="{_fmt(ox)}" y="{_fmt(oy)}" '
            f'width="{_fmt(bw)}" height="{_fmt(bh)}" preserveAspectRatio="none" '
            f'style="image-rendering:pixelated" href="data:image/png;base64,{b64}" '
            f'xlink:href="data:image/png;base64,{b64}"/>'
        )
    lines.append('<g id="fiducials" fill="#000000" stroke="none">')
    rects, polys = fiducial_shapes(layout)
    lines.append(f'<path id="markers" d="{_rects_to_path(rects)}"/>')
    if polys:
        lines.append(f'<path id="numbers" fill-rule="evenodd" d="{_polys_to_path(polys)}"/>')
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
