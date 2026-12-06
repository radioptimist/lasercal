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
    true_L = {c["index"]: np.array(c["L_true"]) for c in truth["coupons"]}
    return np.array([p["L"] - true_L[r.index][p["level"]] for r in results for p in r.patches])


def frame_ids(layout):
    return {m["id"] for m in layout["frame"]["markers"]}


# 4 mm patches at 400 mm/s: the simulated tube lag (0.4 mm) reaches ~1 L* into the
# sampled centre. Still about half a visible step; slower settings do better.
@pytest.mark.parametrize("capture, tol", [("scan", 1.5), ("phone", 1.5)])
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
        assert np.hypot(*r.shift_mm) < 0.25  # blocks are where the markers say
        assert not r.warnings, r.warnings
    assert results[1].settings == {"speed_mm_s": 400, "power_pct": 50, "lines_per_cm": 100}


def test_upside_down_photo_of_lightening_material(layout):
    # Burned slate is the bright part of the scene: expose for it (a phone metering on
    # this small sheet clips the brightest patches, which measure flags as "clipped").
    cam = get_camera("phone", rotation_deg=180, exposure=0.6, **SMALL)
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

    def blot(im, corner):
        x, y, w, h = layout["frame"]["markers"][corner]["rect"]
        pts = np.array([[x - 1, y - 1, 1], [x + w + 1, y + h + 1, 1]]) @ H.T
        (x0, y0), (x1, y1) = (pts[:, :2] / pts[:, 2:]).astype(int)
        im[y0:y1, x0:x1] = im[max(y0 - 5, 0), max(x0 - 5, 0)]

    one = img.copy()
    blot(one, 2)
    results, _ = measure_image(one, layout)
    assert [r.index for r in results] == [0, 1]
    assert results[0].n_markers == 3
    assert np.abs(errors(results, truth)).max() < 1.5  # includes the 400 mm/s block (tube lag)

    two = one.copy()
    blot(two, 0)
    results, _ = measure_image(two, layout)
    assert results == []


def test_wrong_layout_is_flagged(layout):
    img, _ = simulate(layout, get_material("basswood"), get_camera("scan"), seed=0)
    other = json.loads(json.dumps(layout))
    other["layout_hash"] = "deadbeef"
    results, _ = measure_image(img, other)
    assert all(r.qr_hash_ok is False for r in results)
    assert all(any("wrong layout file" in w for w in r.warnings) for r in results)


def test_flat_field_recovers_illumination_and_gap_offset(layout):
    r = 10.0
    W, H = layout["sheet_size_mm"]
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
    assert len(rows) == 2 * len(layout["block"]["patches"])
    assert rows[0].keys() >= {"coupon", "speed_mm_s", "lines_per_cm", "level", "L", "L_mad", "n_px"}
    lv = list(csv.DictReader(open(out["levels"])))
    assert len(lv) == 2 * 16
    assert all(int(r["n_patches"]) >= 1 for r in lv)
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
    valid = frame_ids(layout)
    standard = set(detect_markers(to_uint8(img))) & valid
    assert len(standard) < 3  # the old detector could not register the sheet

    results, markers = measure_image(img, layout)
    assert set(markers) == valid
    assert [r.index for r in results] == [0, 1]
    assert np.abs(errors(results, truth)).max() < 1.5


def test_lenient_passes_never_return_foreign_ids(layout):
    img, _ = simulate(layout, get_material("basswood", fiducial_D=0.15), get_camera("phone", **SMALL), seed=2)
    from lasercal.measure import detect_markers, to_uint8

    valid = frame_ids(layout)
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
        assert set(markers) == frame_ids(layout)
        true_L = {c["index"]: np.array(c["L_true"]) for c in truth["coupons"]}
        for r in results:
            assert r.qr_hash_ok
            err = [p["L"] - true_L[r.index][p["level"]] for p in r.patches]
            assert np.abs(err).max() < 1.5


def test_blocks_displaced_from_the_layout_are_found(layout):
    """The engraving's blocks sit away from where the markers predict (as on the
    second real burn): measure must find them by their pattern and say so."""
    import copy

    engraved = copy.deepcopy(layout)
    moves = {0: (1.2, -1.6), 1: (-0.7, 0.9)}
    for cp in engraved["coupons"]:
        dx, dy = moves[cp["index"]]
        cp["offset_mm"] = [cp["offset_mm"][0] + dx, cp["offset_mm"][1] + dy]
    img, truth = simulate(engraved, get_material("basswood"), get_camera("phone", **SMALL), seed=8)

    results, _ = measure_image(img, layout)  # measured with the *original* layout
    for r in results:
        assert np.allclose(r.shift_mm, moves[r.index], atol=0.15), (r.index, r.shift_mm)
    assert np.abs(errors(results, truth)).max() < 1.5
    assert any("found 2.0 mm from where the markers put it" in w for w in results[0].warnings)


def test_dither_sheet_measures_mean_light():
    """Dithered patches: lightness of the average light, falling with coverage."""
    from lasercal.fit import read_measurements

    sheet = build_layout(TargetSpec(speeds_mm_s=[128], powers_pct=[30], lines_per_cm=100, dither_dots=[240, 0]))
    xcs = get_material("basswood", xcs_floor_pct=12, xcs_white_cutoff=250)  # gray 240 burns, as on real XCS
    img, truth = simulate(sheet, xcs, get_camera("scan"), seed=3)
    results, _ = measure_image(img, sheet)
    (r,) = results
    L_solid = {d: truth["coupons"][0]["L_true"][d] for d in (0, 240)}
    for dot in (0, 240):
        ps = sorted((p["coverage"], p["L"]) for p in r.patches if p["level"] == dot)
        L = np.array([L for _, L in ps])
        assert np.all(np.diff(L) < 1.0)  # more dots -> darker (within noise)
        assert abs(L[-1] - L_solid[dot]) < 1.5  # 100% coverage = the solid patch
    bare = [p["L"] for p in r.patches if p.get("coverage") == 0.0]
    assert abs(bare[0] - 100) < 1.5

    import tempfile
    from lasercal.measure import write_results
    with tempfile.TemporaryDirectory() as d:
        write_results(results, sheet, Path(d) / "m.csv")
        assert read_measurements(Path(d) / "m.csv") == {} or all(
            not v["g"] for v in read_measurements(Path(d) / "m.csv").values())  # fit skips dither patches


def test_calibration_sheet_with_ladder_measures_and_fits(tmp_path):
    """Tone levels and the dither ladder share a block: fit uses the levels only."""
    from lasercal.fit import read_measurements
    from lasercal.measure import write_results

    sheet = build_layout(TargetSpec(levels=16, speeds_mm_s=[64], powers_pct=[30], lines_per_cm=100,
                                    dither_dots=[240], dither_with_levels=True))
    xcs = get_material("basswood", xcs_floor_pct=12, xcs_white_cutoff=250)
    img, truth = simulate(sheet, xcs, get_camera("scan"), seed=4)
    results, _ = measure_image(img, sheet)
    (r,) = results
    ladder = sorted((p["coverage"], p["L"]) for p in r.patches if p["level"] == 240 and "coverage" in p)
    L = np.array([L for _, L in ladder])
    assert len(L) >= 8 and np.all(np.diff(L) < 1.0)  # more dots -> darker
    write_results(results, sheet, tmp_path / "m.csv")
    (d,) = read_measurements(tmp_path / "m.csv").values()
    assert sorted(set(d["g"])) == sorted({p["level"] for p in sheet["block"]["patches"] if "coverage" not in p})
