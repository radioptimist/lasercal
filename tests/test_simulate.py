"""The simulator must agree with its own ground truth.

These tests sample the simulated image directly at the true patch positions
(via the true homography), normalising each patch by the unburned gap around
it. That is a minimal, independent "measurement", so if these pass, any later
disagreement between ``measure``/``fit`` and the truth is in those modules.
"""

import numpy as np
import pytest

from lasercal import color
from lasercal.simulate import MATERIALS, get_camera, get_material, simulate
from lasercal.target import TargetSpec, build_layout


@pytest.fixture(scope="module")
def layout():
    # Large patches: this test checks the simulator itself with a crude point
    # sampler, so keep tube-lag edge effects (0.4 mm at 400 mm/s) well away.
    # No block numbers, so the sampler's ring of bare surface never hits text.
    return build_layout(TargetSpec(levels=16, repeats=2, patch_mm=8, gap_mm=3, marker_mm=10, label=False,
                                   speeds_mm_s=[150, 400], powers_pct=[50]))


def _apply_h(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:]


def sample_patches(img, layout, truth, coupon_index):
    """Relative L* per patch: patch centre vs ring of gap pixels around it."""
    H = np.array(truth["homography_mm_to_px"])
    Y = color.srgb_to_linear(img / 255.0) @ color.M_RGB_TO_XYZ[1]
    cp = layout["coupons"][coupon_index]
    ox, oy = cp["offset_mm"]
    gap = layout["spec"]["gap_mm"]
    out = []
    for p in layout["block"]["patches"]:
        x, y, w, h = p["rect"]
        cx, cy = ox + x + w / 2, oy + y + h / 2
        u = np.linspace(-0.25, 0.25, 9)
        inner = np.array([(cx + a * w, cy + b * h) for a in u for b in u])
        t = np.linspace(-0.5, 0.5, 15)
        d = 0.5 + gap / 2 / w  # middle of the gap, in patch widths
        ring = np.array(
            [(cx + s * w, cy + d * w * sgn) for s in t for sgn in (-1, 1)]
            + [(cx + d * w * sgn, cy + s * h) for s in t for sgn in (-1, 1)]
        )
        vals = []
        for pts in (inner, ring):
            q = np.round(_apply_h(H, pts)).astype(int)
            vals.append(np.median(Y[q[:, 1], q[:, 0]]))
        out.append((p["level"], float(color.y_to_lstar(vals[0] / vals[1]))))
    return out


@pytest.mark.parametrize("capture, tol", [("scan", 1.5), ("phone", 2.0)])
def test_simulation_matches_truth(layout, capture, tol):
    cam = get_camera(capture, width_px=1800, height_px=1350)
    img, truth = simulate(layout, MATERIALS["basswood"], cam, seed=3)
    for ci in range(len(layout["coupons"])):
        L_true = np.array(truth["coupons"][ci]["L_true"])
        meas = sample_patches(img, layout, truth, ci)
        err = np.array([L - L_true[g] for g, L in meas])
        assert np.abs(err).max() < tol, (capture, ci, err)


def test_phone_tone_mapping_biases_measurement(layout):
    """The 'phone-hdr' S-curve must visibly distort lightness: the risk we warn about."""
    cam = get_camera("phone-hdr", width_px=1800, height_px=1350)
    img, truth = simulate(layout, MATERIALS["basswood"], cam, seed=3)
    L_true = np.array(truth["coupons"][0]["L_true"])
    err = np.array([L - L_true[g] for g, L in sample_patches(img, layout, truth, 0)])
    assert np.abs(err).max() > 4.0


def test_true_curve_shape():
    m = MATERIALS["basswood"]
    L = m.true_curve(speed=200, power_pct=40, lpc=100)
    assert np.all(np.diff(L) >= -1e-9), "darkening material: L non-decreasing in g"
    g_fire = 255 * (1 - m.threshold_pct / 40)
    assert np.allclose(L[int(np.ceil(g_fire)) + 1 :], 100.0), "dead zone above firing threshold"
    assert L[0] < 60


def test_faster_is_lighter_and_slate_lightens():
    m = MATERIALS["basswood"]
    assert m.true_curve(100, 50, 100)[0] < m.true_curve(400, 50, 100)[0]
    assert MATERIALS["slate"].true_curve(100, 50, 100)[0] > 100


def test_deterministic(layout):
    cam = get_camera("scan", scan_px_per_mm=4)
    a, _ = simulate(layout, get_material("basswood"), cam, seed=7)
    b, _ = simulate(layout, get_material("basswood"), cam, seed=7)
    assert np.array_equal(a, b)
