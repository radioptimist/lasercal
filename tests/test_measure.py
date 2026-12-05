import csv
import json

from pathlib import Path

import numpy as np
import pytest

from lasercal.measure import (
    background_masks,
    fit_flat_field,
    measure_image,
    run,
)
from lasercal.simulate import get_camera, get_material, simulate, write_simulation
from lasercal.target import TargetSpec, build_layout

SMALL = dict(width_px=2000, height_px=1500)


@pytest.fixture(scope="module")
def layout():
    return build_layout(TargetSpec(levels=16, repeats=2, speeds_mm_s=[150, 400], powers_pct=[50], lines_per_cm=100))


def errors(results, truth):
    out = []
    for r in results:
        Lt = np.array(truth["coupons"][r.index]["L_true"])
        out += [p["L"] - Lt[p["level"]] for p in r.patches]
    return np.array(out)


@pytest.mark.parametrize("capture, tol", [("scan", 1.0), ("phone", 1.5)])
def test_measure_matches_truth(layout, capture, tol):
    img, truth = simulate(layout, get_material("basswood"), get_camera(capture, **SMALL), seed=5)
    results, _ = measure_image(img, layout)
    assert [r.index for r in results] == [0, 1]
    e = errors(results, truth)
    assert np.all(np.isfinite(e))
    assert np.abs(e).max() < tol, e
    for r in results:
        assert r.qr_hash_ok
        assert r.n_markers == 4
        assert abs(r.gap_dL) < 0.5
        assert not r.warnings, r.warnings
    assert results[1].settings == {"speed_mm_s": 400, "power_pct": 50, "lines_per_cm": 100}


def test_upside_down_photo_of_lightening_material(layout):
    cam = get_camera("phone", rotation_deg=180, **SMALL)
    img, truth = simulate(layout, get_material("slate"), cam, seed=2)
    results, _ = measure_image(img, layout)
    assert len(results) == 2
    e = errors(results, truth)
    assert np.abs(e).max() < 1.5
    level0 = [p["L"] for p in results[0].patches if p["level"] == 0]
    assert min(level0) > 110  # slate engraves lighter than its surface


def test_detects_xcs_burning_white_pixels(layout):
    m = get_material("basswood", xcs_min_power_pct=16)
    img, truth = simulate(layout, m, get_camera("scan"), seed=1)
    results, _ = measure_image(img, layout)
    fast = results[1]  # 400 mm/s: white pixels fire just above threshold
    assert fast.gap_dL < -2
    assert any("firing the tube on white" in w for w in fast.warnings)
    # Patches are still measured against true (margin) white.
    assert np.abs(errors(results, truth)).max() < 1.5


def test_survives_a_missing_marker_and_skips_with_two_missing(layout):
    img, truth = simulate(layout, get_material("basswood"), get_camera("scan"), seed=4)
    H = np.array(truth["homography_mm_to_px"])
    geom = layout["coupon"]

    def blot(coupon, corner):
        ox, oy = layout["coupons"][coupon]["offset_mm"]
        x, y, w, h = geom["markers"][corner]["rect"]
        pts = np.array([[ox + x - 1, oy + y - 1, 1], [ox + x + w + 1, oy + y + h + 1, 1]]) @ H.T
        (x0, y0), (x1, y1) = (pts[:, :2] / pts[:, 2:]).astype(int)
        img[y0:y1, x0:x1] = img[y0 - 5, x0 - 5]

    blot(0, 2)
    blot(1, 0)
    blot(1, 3)
    results, _ = measure_image(img, layout)
    assert [r.index for r in results] == [0]
    assert results[0].n_markers == 3
    assert np.abs(errors(results, truth)).max() < 1.0


def test_wrong_layout_is_flagged(layout):
    img, _ = simulate(layout, get_material("basswood"), get_camera("scan"), seed=0)
    other = json.loads(json.dumps(layout))
    other["layout_hash"] = "deadbeef"
    results, _ = measure_image(img, other)
    assert all(r.qr_hash_ok is False for r in results)
    assert all(any("wrong layout file" in w for w in r.warnings) for r in results)


def test_flat_field_recovers_illumination_and_gap_offset(layout):
    r = 10.0
    W, H = layout["coupon"]["size_mm"]
    shape = (int(round(H * r)), int(round(W * r)))
    bg, gap = background_masks(layout, shape, r)
    v, u = np.mgrid[-1 : 1 : shape[0] * 1j, -1 : 1 : shape[1] * 1j]
    illum = np.exp(0.2 * u - 0.1 * v + 0.15 * u * v - 0.1 * u**2)
    rng = np.random.default_rng(0)
    Y = 0.6 * illum * np.where(gap, 0.95, 1.0) * (1 + 0.01 * rng.standard_normal(shape))
    Y[rng.random(shape) < 0.02] *= 0.3  # dust: robust fit must ignore it
    ff = fit_flat_field(Y, bg, gap, degree=2)
    F = ff.evaluate()
    assert np.allclose(F / (0.6 * illum), 1.0, atol=0.01)
    assert abs(ff.gap_ratio - 0.95) < 0.003


def test_cli_outputs(layout, tmp_path):
    lp = tmp_path / "t.layout.json"
    lp.write_text(json.dumps(layout))
    img, _ = simulate(layout, get_material("basswood"), get_camera("scan"), seed=0)
    paths = write_simulation(img, _, tmp_path / "scan.png")
    results, _, out = run(paths["image"], lp, tmp_path / "meas.csv", debug=tmp_path / "dbg.png")
    rows = list(csv.DictReader(open(out["patches"])))
    assert len(rows) == 2 * len(layout["coupon"]["patches"])
    assert rows[0].keys() >= {"coupon", "speed_mm_s", "lines_per_cm", "level", "L", "L_mad", "n_px"}
    lv = list(csv.DictReader(open(out["levels"])))
    assert len(lv) == 2 * 16
    assert all(int(r["n_patches"]) >= 2 for r in lv)
    summ = json.loads(open(out["summary"]).read())
    assert summ["coupons"][0]["qr_layout_match"] is True
    assert Path(out["debug"]).exists()


def test_pale_markers_like_a_real_maple_burn(layout):
    """Fiducials engraved deep but barely darkened (as in the first real burn).

    The standard single-pass detector misses most of them; the multi-pass
    detector must find every marker and the measurement must stay accurate.
    """
    from lasercal.measure import detect_markers, to_uint8

    pale = get_material("basswood", fiducial_D=0.2)
    img, truth = simulate(layout, pale, get_camera("phone", **SMALL), seed=6)
    valid = {m for cp in layout["coupons"] for m in cp["marker_ids"]}
    standard = set(detect_markers(to_uint8(img))) & valid
    assert len(standard) < 4  # the old detector could not measure even one coupon reliably

    results, markers = measure_image(img, layout)
    assert set(markers) == valid
    assert [r.index for r in results] == [0, 1]
    assert np.abs(errors(results, truth)).max() < 1.5


def test_lenient_passes_never_return_foreign_ids(layout):
    img, _ = simulate(layout, get_material("basswood", fiducial_D=0.15), get_camera("phone", **SMALL), seed=2)
    from lasercal.measure import detect_markers, to_uint8

    valid = {m for cp in layout["coupons"] for m in cp["marker_ids"]}
    assert set(detect_markers(to_uint8(img), valid)) <= valid


def test_two_sheets_share_one_photo():
    """Sheets numbered apart (target --first-coupon) can be photographed together."""
    sheet_a = build_layout(TargetSpec(levels=12, speeds_mm_s=[150, 400], powers_pct=[50], lines_per_cm=100))
    sheet_b = build_layout(TargetSpec(levels=12, speeds_mm_s=[200], powers_pct=[30, 60], lines_per_cm=100,
                                      first_index=2))
    cam = get_camera("scan", scan_px_per_mm=8)
    img_a, truth_a = simulate(sheet_a, get_material("basswood"), cam, seed=1)
    img_b, truth_b = simulate(sheet_b, get_material("basswood"), cam, seed=2)
    h = max(img_a.shape[0], img_b.shape[0])

    def pad(im):
        return np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0)), constant_values=40)

    photo = np.hstack([pad(img_a), pad(img_b)])  # both sheets in one "photo"

    for layout, truth, expect in ((sheet_a, truth_a, [0, 1]), (sheet_b, truth_b, [2, 3])):
        results, markers = measure_image(photo, layout)
        assert [r.index for r in results] == expect
        assert set(markers) == {m for cp in layout["coupons"] for m in cp["marker_ids"]}
        true_L = {c["index"]: np.array(c["L_true"]) for c in truth["coupons"]}
        for r in results:
            assert r.qr_hash_ok
            err = [p["L"] - true_L[r.index][p["level"]] for p in r.patches]
            assert np.abs(err).max() < 1.5
