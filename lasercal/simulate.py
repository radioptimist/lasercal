"""Synthetic engrave + capture: a forward model for testing without a laser.

Given a coupon layout, this renders what the engraved sheet would look like
and then what a phone camera (or flatbed scanner) would record. It also writes
the *ground truth* (the true tone curve of every coupon and the exact
mm -> image homography), so the measurement and fitting code can be checked
against known answers.

Engrave model
-------------
XCS grayscale mode is assumed to map pixel value ``g`` (0 = black) linearly to
commanded power between an optional floor and the job's power setting::

    P_cmd(g) = P_min + (P_max - P_min) (1 - g / 255)              [% of tube]

Optionally, as measured on real XCS burns, every non-white gray gets at least a
floor power, and grays at or above a cutoff are treated as white (no firing)::

    P_cmd(g) = max(P_floor, P_cmd(g))   for g <  g_cut
    P_cmd(g) = 0                        for g >= g_cut

This produces a jump from the lightest burn straight to bare material.

The glass CO2 tube does not lase below a threshold drive ``P_th``. Above it,
output rises linearly (the standard laser characteristic, output proportional
to pump excess), reaching full tube power at 100 %. The output follows the
command with first-order lag ``tau`` (seconds). Along a scan line moving at
``v`` that becomes a spatial exponential with length ``tau * v``. The P2 scans
bidirectionally, so the smear alternates direction per line::

    P_out = lag( 100 * max(0, P_cmd - P_th) / (100 - P_th) )   [% of tube]

Areal energy density, with line spacing ``d = 10 / lpc`` mm::

    E = (P_out/100 * P_tube) / (v d)        [J / mm^2]

Heat diffuses away during slow passes, so slow scanning is less efficient per
joule. That is modelled with a weak speed exponent ``beta``; with
``beta = 0`` all curves would collapse onto a single function of E::

    E_eff = E (v / v_ref) ** beta

Burn fraction, a Weibull-type saturating response (sigmoid in log E)::

    D = 1 - exp( -(E_eff / E0) ** k )               in [0, 1)

Reflectance (luminance Y) mixes material white and fully burnt material::

    Y = Y_white (1 - D) + Y_burn D

so the *relative* lightness that ``measure`` should recover is::

    L_rel(g) = L*( Y / Y_white ) = L*( 1 - (1 - Y_burn/Y_white) D(g) )

Wood grain modulates both the white reflectance (a few %) and the burn
susceptibility ``E0`` (about 10 %), so patches are textured like real wood.

Capture model
-------------
Sheet reflectance (linear RGB) -> lamp gradient -> perspective warp (phone)
or a straight fronto-parallel scan -> vignetting -> defocus blur ->
signal-dependent noise -> tone curve (plain sRGB, or an S-shaped "phone" curve
that shows the bias a phone's tone mapping introduces) -> 8 bits -> JPEG.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import lfilter

from . import color
from .target import load_layout, render_patch_bitmap, render_sheet

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


@dataclass
class MaterialModel:
    """Laser + material response (see module docstring for the equations)."""

    name: str = "basswood"
    tube_watts: float = 55.0
    threshold_pct: float = 10.0  # tube does not fire below this commanded %
    xcs_min_power_pct: float = 0.0  # power XCS commands for white pixels
    xcs_floor_pct: float = 0.0  # minimum power for every gray below the cutoff
    xcs_white_cutoff: float | None = None  # grays >= this don't fire at all (None: no cutoff)
    tau_s: float = 1e-3  # tube response time constant
    E0: float = 0.5  # J/mm^2 at which D = 1 - 1/e
    k: float = 1.5  # steepness of the burn response
    beta: float = 0.15  # speed efficiency exponent (0 = pure energy law)
    v_ref: float = 100.0  # mm/s
    L_white: float = 85.0  # absolute L* of unburned material
    L_burn: float = 22.0  # absolute L* of fully burnt material
    ab_white: tuple[float, float] = (2.5, 17.0)
    ab_burn: tuple[float, float] = (2.0, 4.0)
    ab_bump: tuple[float, float] = (8.0, 14.0)  # extra brown/orange mid-burn chroma
    grain_white: float = 0.03  # relative reflectance modulation by grain
    grain_burn: float = 0.10  # relative E0 modulation by grain
    grain_period_mm: float = 1.6
    spot_mm: float = 0.08  # beam blur (Gaussian sigma)
    fiducial_D: float = 0.95  # burn fraction of the vector fiducial layer
    default_speed: float = 200.0  # used when a coupon has no recorded setting
    default_power: float = 40.0
    default_lpc: float = 100.0

    def tube_output(self, P_cmd_pct):
        """Optical output (% of full tube power) for commanded power: threshold-linear."""
        P = np.asarray(P_cmd_pct, dtype=float)
        return 100.0 * np.clip(P - self.threshold_pct, 0.0, None) / (100.0 - self.threshold_pct)

    def burn_fraction(self, P_cmd_pct, speed, lpc, E0_scale=1.0):
        """Steady-state burn fraction D for commanded power (no lag)."""
        return self._D_from_power(self.tube_output(P_cmd_pct), speed, lpc, E0_scale)

    def _D_from_power(self, P_out_pct, speed, lpc, E0_scale=1.0):
        d = 10.0 / lpc
        E = (np.asarray(P_out_pct) / 100.0 * self.tube_watts) / (speed * d)
        E_eff = E * (speed / self.v_ref) ** self.beta
        return 1.0 - np.exp(-((E_eff / (self.E0 * E0_scale)) ** self.k))

    def commanded_power(self, g, power_pct):
        g = np.asarray(g, dtype=float)
        P = self.xcs_min_power_pct + (power_pct - self.xcs_min_power_pct) * (1.0 - g / 255.0)
        if self.xcs_white_cutoff is not None:
            P = np.where(g < self.xcs_white_cutoff, np.maximum(P, self.xcs_floor_pct), 0.0)
        elif self.xcs_floor_pct > 0:
            P = np.maximum(P, self.xcs_floor_pct)
        return P

    @property
    def burn_ratio(self) -> float:
        """Y_burn / Y_white (< 1 for materials that darken)."""
        return float(color.lstar_to_y(self.L_burn) / color.lstar_to_y(self.L_white))

    def true_curve(self, speed, power_pct, lpc, g=None) -> np.ndarray:
        """Ground-truth relative L* (white = 100) for input gray g, steady state."""
        g = np.arange(256) if g is None else np.asarray(g)
        D = self.burn_fraction(self.commanded_power(g, power_pct), speed, lpc)
        return color.y_to_lstar(1.0 - (1.0 - self.burn_ratio) * D)

    def rgb_lut(self, n: int = 1024) -> np.ndarray:
        """Linear RGB reflectance of the material as a function of D (n x 3)."""
        D = np.linspace(0, 1, n)
        Y = color.lstar_to_y(self.L_white) * ((1 - D) + self.burn_ratio * D)
        L = color.y_to_lstar(Y)
        s = np.sin(np.pi * D)
        a = self.ab_white[0] * (1 - D) + self.ab_burn[0] * D + self.ab_bump[0] * s
        b = self.ab_white[1] * (1 - D) + self.ab_burn[1] * D + self.ab_bump[1] * s
        lab = np.stack([L, a, b], axis=-1)
        return np.clip(color.xyz_to_linear_rgb(color.lab_to_xyz(lab)), 0, None)


MATERIALS: dict[str, MaterialModel] = {
    "basswood": MaterialModel(),
    "plywood": MaterialModel(
        name="plywood", E0=0.7, k=1.3, L_white=80.0, L_burn=25.0, ab_white=(4.0, 22.0), grain_burn=0.2
    ),
    # Slate *lightens* when engraved: exercises curve-direction auto-detection.
    "slate": MaterialModel(
        name="slate", E0=0.4, k=2.0, beta=0.0, L_white=38.0, L_burn=62.0,
        ab_white=(0.0, -2.0), ab_burn=(0.0, 0.0), ab_bump=(0.0, 0.0),
        grain_white=0.02, grain_burn=0.05, grain_period_mm=6.0,
    ),
}


@dataclass
class CameraModel:
    """Image capture. ``mode`` is 'phone' (perspective) or 'scan' (flatbed)."""

    mode: str = "phone"
    width_px: int = 4032
    height_px: int = 3024
    fill: float = 0.85  # fraction of the frame the sheet spans
    rotation_deg: float | None = None  # None = random in [-8, 8]
    perspective: float = 0.05  # corner jitter, fraction of frame
    scan_px_per_mm: float = 12.0  # 'scan' mode: ~300 DPI
    lamp_gradient: float = 0.15  # relative illumination change across the sheet
    vignette: float = 0.25  # relative falloff at the frame corners
    exposure: float = 0.80  # linear value of unburned material at frame centre
    blur_px: float = 1.0
    shot_noise: float = 4e-4  # variance per unit signal (linear)
    read_noise: float = 2e-3  # std (linear)
    tone: str = "srgb"  # 'srgb' or 'phone' (S-curve on top of sRGB)
    jpeg_quality: int = 90
    table_reflectance: float = 0.06
    material_margin_mm: float = 15.0


CAPTURES: dict[str, CameraModel] = {
    "phone": CameraModel(),
    "phone-hdr": CameraModel(tone="phone"),
    "scan": CameraModel(mode="scan", lamp_gradient=0.03, vignette=0.0, blur_px=0.6, perspective=0.0),
}


# --------------------------------------------------------------------------
# Engrave
# --------------------------------------------------------------------------


def _smooth_noise(shape, sigma_px, rng) -> np.ndarray:
    """Unit-variance Gaussian random field with correlation length ~sigma_px.

    For large sigma the field is generated on a coarse grid (sigma ~ 4 coarse
    px) and upsampled bicubically: same statistics, a tiny fraction of the cost.
    """
    h, w = shape
    f = max(1, int(sigma_px // 4))
    small = (h, w) if f == 1 else (-(-h // f) + 1, -(-w // f) + 1)
    n = gaussian_filter(rng.standard_normal(small).astype(np.float32), sigma_px / f, mode="wrap")
    if f > 1:
        n = cv2.resize(n, (small[1] * f, small[0] * f), interpolation=cv2.INTER_CUBIC)[:h, :w]
    return n / (n.std() + 1e-12)


def wood_grain(shape, ppm, period_mm, rng) -> np.ndarray:
    """Zero-mean, unit-amplitude grain field: wavy stripes along x."""
    h, w = shape
    y = np.arange(h, dtype=np.float32)[:, None] / ppm
    x = np.arange(w, dtype=np.float32)[None, :] / ppm
    warp = 2.0 * _smooth_noise(shape, 25 * ppm, rng)
    phase = 2 * np.pi * (y / period_mm) + warp + 0.02 * x
    g = 0.7 * np.sin(phase) ** 3 + 0.3 * _smooth_noise(shape, 0.4 * ppm, rng)
    return (g / (np.abs(g).max() + 1e-12)).astype(np.float32)


def _lag(P: np.ndarray, length_px: float) -> np.ndarray:
    """First-order lag along x; alternate rows scan in opposite directions."""
    if length_px <= 1e-6:
        return P
    a = 1.0 - np.exp(-1.0 / length_px)
    out = np.empty_like(P)
    out[0::2] = lfilter([a], [1.0, a - 1.0], P[0::2], axis=1)
    out[1::2] = lfilter([a], [1.0, a - 1.0], P[1::2, ::-1], axis=1)[:, ::-1]
    return out


def coupon_settings(cp: dict, m: MaterialModel) -> tuple[float, float, float]:
    s = cp["settings"]
    return (
        s["speed_mm_s"] if s["speed_mm_s"] is not None else m.default_speed,
        s["power_pct"] if s["power_pct"] is not None else m.default_power,
        s["lines_per_cm"] if s["lines_per_cm"] is not None else m.default_lpc,
    )


def engrave(layout: dict, m: MaterialModel, rng: np.random.Generator, margin_mm: float):
    """Render the engraved sheet.

    Returns (linear RGB float32 image, px_per_mm, origin_mm) where pixel (0, 0)
    sits at sheet coordinate ``-origin_mm`` (the material extends past the
    layout by ``margin_mm``).
    """
    ppm = layout["spec"]["px_per_mm"]
    sw, sh = layout["sheet_size_mm"]
    H = int(round((sh + 2 * margin_mm) * ppm))
    W = int(round((sw + 2 * margin_mm) * ppm))
    grain = wood_grain((H, W), ppm, m.grain_period_mm, rng)
    D = np.zeros((H, W), np.float32)

    bmp = render_patch_bitmap(layout).astype(np.float32)  # one block; identical for every setting
    for cp in layout["coupons"]:
        speed, power, lpc = coupon_settings(cp, m)
        P = m.tube_output(m.commanded_power(bmp, power))
        P = _lag(P, m.tau_s * speed * ppm)
        ox, oy = cp["offset_mm"]
        r0 = int(round((oy + margin_mm) * ppm))
        c0 = int(round((ox + margin_mm) * ppm))
        sl = np.s_[r0 : r0 + P.shape[0], c0 : c0 + P.shape[1]]
        E0_scale = 1.0 + m.grain_burn * grain[sl]
        D[sl] = m._D_from_power(P, speed, lpc, E0_scale)

    fid = render_sheet(layout, ppm, patches=False, fiducials=True)
    pad = int(round(margin_mm * ppm))
    fid_D = m.fiducial_D * (1.0 - fid.astype(np.float32) / 255.0)
    region = D[pad : pad + fid.shape[0], pad : pad + fid.shape[1]]
    np.maximum(region, fid_D[: region.shape[0], : region.shape[1]], out=region)

    if m.spot_mm > 0:
        D = gaussian_filter(D, m.spot_mm * ppm)

    lut = m.rgb_lut().astype(np.float32)
    idx = np.clip(np.round(D * (len(lut) - 1)), 0, len(lut) - 1).astype(np.int32)
    rgb = lut[idx] * (1.0 + m.grain_white * grain)[..., None]
    return rgb, ppm, margin_mm


# --------------------------------------------------------------------------
# Capture
# --------------------------------------------------------------------------


def _phone_tone(x: np.ndarray) -> np.ndarray:
    """sRGB encode followed by a contrast S-curve, like phone tone mapping."""
    s = color.linear_to_srgb(x)
    smooth = s * s * (3 - 2 * s)
    return 0.6 * s + 0.4 * smooth


def capture(rgb: np.ndarray, ppm: float, origin_mm: float, cam: CameraModel, rng: np.random.Generator):
    """Photograph/scan the engraved sheet.

    Returns (uint8 RGB image, 3x3 homography mapping *sheet mm* -> image px).
    """
    Hs, Ws = rgb.shape[:2]

    # Lamp gradient in sheet space (a light off to one side).
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:Hs, 0:Ws].astype(np.float32)
    u = ((xx / Ws - 0.5) * np.cos(ang) + (yy / Hs - 0.5) * np.sin(ang)).astype(np.float32)
    rgb = rgb * (1.0 + cam.lamp_gradient * u)[..., None]
    del xx, yy, u

    # sheet px -> sheet mm
    S = np.array([[1 / ppm, 0, -origin_mm], [0, 1 / ppm, -origin_mm], [0, 0, 1]])

    if cam.mode == "scan":
        k = cam.scan_px_per_mm
        Wi, Hi = int(round(Ws / ppm * k)), int(round(Hs / ppm * k))
        A = np.array([[k / ppm, 0, 0], [0, k / ppm, 0], [0, 0, 1]], float)
    else:
        Wi, Hi = cam.width_px, cam.height_px
        if (Ws > Hs) != (Wi > Hi):
            Wi, Hi = Hi, Wi
        s = cam.fill * min(Wi / Ws, Hi / Hs)
        th = np.deg2rad(cam.rotation_deg if cam.rotation_deg is not None else rng.uniform(-8, 8))
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        src = np.array([[0, 0], [Ws, 0], [Ws, Hs], [0, Hs]], float)
        dst = (src - [Ws / 2, Hs / 2]) * s @ R.T + [Wi / 2, Hi / 2]
        dst += rng.uniform(-1, 1, size=(4, 2)) * cam.perspective * min(Wi, Hi)
        A = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))

    table = cam.table_reflectance
    img = cv2.warpPerspective(
        rgb.astype(np.float32), A, (Wi, Hi), flags=cv2.INTER_AREA if cam.mode == "scan" else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(table, table, table),
    )
    del rgb

    # Exposure: put the brightest channel of the brightest material at
    # `exposure` (linear), as auto-exposure does to avoid clipping. The 95th
    # percentile is a robust stand-in for "brightest material".
    white_ref = max(float(np.percentile(img[::7, ::7].max(axis=-1), 95)), 1e-3)
    img *= cam.exposure / white_ref

    if cam.vignette > 0:
        yy, xx = np.mgrid[0:Hi, 0:Wi].astype(np.float32)
        r2 = ((xx - Wi / 2) ** 2 + (yy - Hi / 2) ** 2) / ((Wi / 2) ** 2 + (Hi / 2) ** 2)
        img *= (1.0 - cam.vignette * r2)[..., None]
        del xx, yy, r2
    if cam.blur_px > 0:
        img = cv2.GaussianBlur(img, (0, 0), cam.blur_px)

    sigma = np.sqrt(cam.shot_noise * np.clip(img, 0, None) + cam.read_noise**2)
    img = img + sigma * rng.standard_normal(img.shape).astype(np.float32)
    img = np.clip(img, 0, 1)

    enc = _phone_tone(img) if cam.tone == "phone" else color.linear_to_srgb(img)
    out = np.clip(np.round(enc * 255), 0, 255).astype(np.uint8)
    return out, A @ np.linalg.inv(S)


# --------------------------------------------------------------------------
# Top level
# --------------------------------------------------------------------------


def simulate(
    layout: dict,
    material: MaterialModel,
    camera: CameraModel,
    seed: int = 0,
) -> tuple[np.ndarray, dict]:
    """Engrave + capture. Returns (RGB uint8 image, ground-truth dict)."""
    rng = np.random.default_rng(seed)
    rgb, ppm, origin = engrave(layout, material, rng, camera.material_margin_mm)
    img, H = capture(rgb, ppm, origin, camera, rng)

    coupons = []
    for cp in layout["coupons"]:
        speed, power, lpc = coupon_settings(cp, material)
        coupons.append(
            {
                "index": cp["index"],
                "speed_mm_s": speed,
                "power_pct": power,
                "lines_per_cm": lpc,
                "L_true": np.round(material.true_curve(speed, power, lpc), 4).tolist(),
            }
        )
    truth = {
        "seed": seed,
        "layout_hash": layout["layout_hash"],
        "material": asdict(material),
        "camera": asdict(camera),
        "homography_mm_to_px": H.tolist(),
        "curve_note": "L_true[g] = relative L* (unburned material = 100) for input gray g = 0..255",
        "coupons": coupons,
    }
    return img, truth


def write_simulation(img: np.ndarray, truth: dict, out: Path) -> dict:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if out.suffix.lower() in {".jpg", ".jpeg"}:
        cv2.imwrite(str(out), bgr, [cv2.IMWRITE_JPEG_QUALITY, truth["camera"]["jpeg_quality"]])
    else:
        cv2.imwrite(str(out), bgr)
    truth_path = out.with_name(out.stem + ".truth.json")
    truth_path.write_text(json.dumps(truth, indent=1))
    return {"image": str(out), "truth": str(truth_path)}


def get_material(name: str, **overrides) -> MaterialModel:
    if name not in MATERIALS:
        raise ValueError(f"unknown material {name!r}; choose from {sorted(MATERIALS)}")
    return replace(MATERIALS[name], **{k: v for k, v in overrides.items() if v is not None})


def get_camera(name: str, **overrides) -> CameraModel:
    if name not in CAPTURES:
        raise ValueError(f"unknown capture {name!r}; choose from {sorted(CAPTURES)}")
    return replace(CAPTURES[name], **{k: v for k, v in overrides.items() if v is not None})


def run(layout_path: Path, out: Path, material: str = "basswood", capture_mode: str = "phone", seed: int = 0, **kw):
    layout = load_layout(layout_path)
    mat_keys = set(MaterialModel.__dataclass_fields__)
    cam_keys = set(CameraModel.__dataclass_fields__)
    m = get_material(material, **{k: v for k, v in kw.items() if k in mat_keys})
    c = get_camera(capture_mode, **{k: v for k, v in kw.items() if k in cam_keys})
    img, truth = simulate(layout, m, c, seed)
    return write_simulation(img, truth, out), truth
