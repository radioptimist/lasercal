"""Colour conversions: sRGB <-> linear RGB <-> CIE XYZ (D65) <-> CIELAB.

All functions are vectorised over leading axes; colour channels live on the
last axis. sRGB values are floats in [0, 1] (divide 8-bit data by 255 first).

Math
----
sRGB transfer function (IEC 61966-2-1), per channel ``c`` in [0, 1]::

    decode:  C = c / 12.92                      if c <= 0.04045
             C = ((c + 0.055) / 1.055) ** 2.4   otherwise
    encode:  c = 12.92 C                        if C <= 0.0031308
             c = 1.055 C ** (1/2.4) - 0.055     otherwise

Linear RGB -> XYZ uses the standard sRGB/D65 primaries matrix ``M``.

CIELAB relative to a white point ``(Xn, Yn, Zn)``::

    L* = 116 f(Y/Yn) - 16
    a* = 500 (f(X/Xn) - f(Y/Yn))
    b* = 200 (f(Y/Yn) - f(Z/Zn))

    f(t) = t ** (1/3)                 if t > (6/29)^3
         = t / (3 (6/29)^2) + 4/29    otherwise

For calibration we usually pass the *measured material white* as the white
point, so unburned material has L* = 100 by construction.
"""

from __future__ import annotations

import numpy as np

# sRGB (D65) linear RGB -> XYZ, Y normalised so that white has Y = 1.
M_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
M_XYZ_TO_RGB = np.linalg.inv(M_RGB_TO_XYZ)

#: D65 reference white in XYZ with Y = 1.
WHITE_D65 = M_RGB_TO_XYZ @ np.ones(3)

_DELTA = 6.0 / 29.0


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """Decode sRGB-encoded values in [0, 1] to linear light."""
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(C: np.ndarray) -> np.ndarray:
    """Encode linear-light values in [0, 1] to sRGB."""
    C = np.clip(np.asarray(C, dtype=float), 0.0, None)
    return np.where(C <= 0.0031308, 12.92 * C, 1.055 * C ** (1.0 / 2.4) - 0.055)


def linear_rgb_to_xyz(rgb: np.ndarray) -> np.ndarray:
    """Linear RGB (last axis = 3) -> XYZ (D65)."""
    return np.asarray(rgb, dtype=float) @ M_RGB_TO_XYZ.T


def xyz_to_linear_rgb(xyz: np.ndarray) -> np.ndarray:
    """XYZ (D65) -> linear RGB (last axis = 3)."""
    return np.asarray(xyz, dtype=float) @ M_XYZ_TO_RGB.T


def _f(t: np.ndarray) -> np.ndarray:
    return np.where(t > _DELTA**3, np.cbrt(t), t / (3 * _DELTA**2) + 4.0 / 29.0)


def _finv(f: np.ndarray) -> np.ndarray:
    return np.where(f > _DELTA, f**3, 3 * _DELTA**2 * (f - 4.0 / 29.0))


def y_to_lstar(Y: np.ndarray, Yn: float = 1.0) -> np.ndarray:
    """Relative luminance Y -> L* (0..100) for white luminance ``Yn``."""
    return 116.0 * _f(np.asarray(Y, dtype=float) / Yn) - 16.0


def lstar_to_y(L: np.ndarray, Yn: float = 1.0) -> np.ndarray:
    """L* (0..100) -> relative luminance Y for white luminance ``Yn``."""
    return Yn * _finv((np.asarray(L, dtype=float) + 16.0) / 116.0)


def xyz_to_lab(xyz: np.ndarray, white: np.ndarray = WHITE_D65) -> np.ndarray:
    """XYZ -> CIELAB relative to ``white`` (XYZ triple)."""
    xyz = np.asarray(xyz, dtype=float)
    fx, fy, fz = (_f(xyz[..., i] / white[i]) for i in range(3))
    return np.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], axis=-1)


def lab_to_xyz(lab: np.ndarray, white: np.ndarray = WHITE_D65) -> np.ndarray:
    """CIELAB -> XYZ relative to ``white`` (XYZ triple)."""
    lab = np.asarray(lab, dtype=float)
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    return np.stack([white[0] * _finv(fx), white[1] * _finv(fy), white[2] * _finv(fz)], axis=-1)


def srgb_to_lab(srgb: np.ndarray, white: np.ndarray = WHITE_D65) -> np.ndarray:
    """sRGB in [0, 1] -> CIELAB."""
    return xyz_to_lab(linear_rgb_to_xyz(srgb_to_linear(srgb)), white)


def lab_to_srgb(lab: np.ndarray, white: np.ndarray = WHITE_D65) -> np.ndarray:
    """CIELAB -> sRGB in [0, 1] (clipped)."""
    return np.clip(linear_to_srgb(xyz_to_linear_rgb(lab_to_xyz(lab, white))), 0.0, 1.0)


def gray8_to_lstar(g: np.ndarray) -> np.ndarray:
    """8-bit sRGB gray value -> L* (display-referred, D65 white)."""
    return y_to_lstar(srgb_to_linear(np.asarray(g, dtype=float) / 255.0))


def lstar_to_gray8(L: np.ndarray) -> np.ndarray:
    """L* -> 8-bit sRGB gray value as float (not rounded)."""
    return 255.0 * linear_to_srgb(lstar_to_y(L))
