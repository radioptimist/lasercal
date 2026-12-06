import json

import numpy as np
import pytest

from lasercal.cli import main
from lasercal.fit import fit_curve, pav
from lasercal.measure import measure_image, write_results
from lasercal.profile import load_profile, profile_from_fit, profile_inverse, save_profile
from lasercal.simulate import MATERIALS, get_camera, simulate
from lasercal.target import TargetSpec, build_layout, patch_levels


def synth(material="basswood", speed=200, power=50, lpc=100, levels=32, repeats=2, noise=0.3, seed=0):
    m = MATERIALS[material]
    g = np.repeat(patch_levels(levels), repeats).astype(float)
    rng = np.random.default_rng(seed)
    L = m.true_curve(speed, power, lpc, g) + noise * rng.standard_normal(g.size)
    return g, L, m.true_curve(speed, power, lpc)


def test_pav_matches_bruteforce():
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = rng.normal(size=7).cumsum() * 0.3 + rng.normal(size=7)
        w = rng.uniform(0.5, 2, size=7)
        fit = np.empty(7)
        for a, b, v, _ in pav(y, w):
            fit[a:b] = v
        assert np.all(np.diff(fit) >= -1e-12)
        # KKT check: any monotone perturbation direction doesn't reduce the cost.
        base = np.sum(w * (fit - y) ** 2)
        for _ in range(200):
            cand = np.sort(fit + 0.05 * rng.normal(size=7))
            assert np.sum(w * (cand - y) ** 2) >= base - 1e-9


@pytest.mark.parametrize("speed, power", [(100, 30), (200, 50), (400, 60), (100, 80)])
def test_recovers_true_curve(speed, power):
    g, L, truth = synth(speed=speed, power=power)
    fit = fit_curve(g, L)
    gi = np.arange(256)
    use = (gi >= fit.g_lo) & (gi <= fit.g_hi)
    assert np.abs(fit.forward(gi)[use] - truth[use]).max() < 1.5
    # The tube stops firing where commanded power reaches the threshold.
    g_fire = 255 * (1 - MATERIALS["basswood"].threshold_pct / power)
    assert fit.dead_zone is not None and abs(fit.dead_zone[0] - g_fire) < 12
    assert fit.direction == 1


def test_detects_saturation_at_high_energy():
    g, L, _ = synth(speed=100, power=80, noise=0.2)
    fit = fit_curve(g, L)
    assert fit.saturation is not None and fit.saturation[1] > 60
    assert np.all(np.isclose(fit.forward(np.arange(0, int(fit.saturation[1]))), fit.forward(0)))


def test_lut_darkening():
    g, L, _ = synth()
    fit = fit_curve(g, L)
    assert np.all(np.diff(fit.lut[:-1]) >= 0)
    assert fit.lut[255] == 255.0  # paper white = no burn, not the threshold edge
    assert abs(fit.lut[0] - fit.g_lo) < 1e-6
    # Inverse round trip over the usable range.
    Lt = np.linspace(fit.L_min, fit.L_max, 50)
    assert np.allclose(fit.forward(fit.inverse(Lt)), Lt, atol=0.05)


def test_lightening_material():
    g, L, truth = synth("slate", speed=150, power=50)
    fit = fit_curve(g, L)
    assert fit.direction == -1
    assert fit.L_max > 100 and abs(fit.L_min - 100) < 1
    assert fit.lut[0] == 255.0  # darkest desired tone = unburned slate
    assert np.all(np.diff(fit.lut[1:]) <= 0)
    Lt = np.linspace(fit.L_min, fit.L_max, 50)
    assert np.allclose(fit.forward(fit.inverse(Lt)), Lt, atol=0.05)


def test_clip_dark():
    g, L, _ = synth(speed=100, power=60)
    full = fit_curve(g, L)
    clipped = fit_curve(g, L, clip_dark=full.L_min + 15)
    assert abs(clipped.L_min - (full.L_min + 15)) < 1e-9
    assert clipped.g_lo > full.g_lo
    assert abs(clipped.forward(clipped.lut[0]) - clipped.L_min) < 0.1


def test_glossy_char_warning():
    g, L, _ = synth(speed=100, power=60, noise=0.2)
    L = L.copy()
    L[g < 40] += 12  # darkest patches read lighter (specular char)
    fit = fit_curve(g, L)
    assert any("clip-dark" in w for w in fit.warnings)
    assert np.all(np.diff(fit.forward(np.arange(256))) >= -1e-9)


def test_profile_roundtrip(tmp_path):
    g, L, _ = synth()
    fit = fit_curve(g, L, {"speed_mm_s": 200, "power_pct": 50, "lines_per_cm": 100}, coupon=0)
    prof = profile_from_fit(fit, {"material": "test"})
    save_profile(prof, tmp_path / "p.json")
    back = load_profile(tmp_path / "p.json")
    assert back["metadata"]["material"] == "test" and back["metadata"]["speed_mm_s"] == 200
    Lt = np.linspace(fit.L_min, fit.L_max, 40)
    assert np.abs(profile_inverse(back, Lt) - fit.inverse(Lt)).max() < 0.25
    back["lut"]["values"] = back["lut"]["values"][:10]
    (tmp_path / "bad.json").write_text(json.dumps(back))
    with pytest.raises(ValueError):
        load_profile(tmp_path / "bad.json")


def test_round_trip_target_simulate_measure_fit(tmp_path):
    """Handoff verification #1: recovered f within 1.5 L* of truth over the usable range."""
    layout = build_layout(TargetSpec(levels=32, repeats=2, speeds_mm_s=[120, 350], powers_pct=[45]))
    img, truth = simulate(layout, MATERIALS["basswood"], get_camera("phone", width_px=2400, height_px=1800), seed=9)
    results, _ = measure_image(img, layout)
    assert len(results) == 2
    write_results(results, layout, tmp_path / "meas.csv")
    for r in results:
        g = np.array([p["level"] for p in r.patches], float)
        L = np.array([p["L"] for p in r.patches])
        fit = fit_curve(g, L, r.settings, r.index)
        Lt = np.array(truth["coupons"][r.index]["L_true"])
        gi = np.arange(256)
        use = (gi >= fit.g_lo) & (gi <= fit.g_hi)
        assert np.abs(fit.forward(gi)[use] - Lt[use]).max() < 1.5

    rc = main(["fit", "--meas", str(tmp_path / "meas.csv"), "--out", str(tmp_path / "prof" / "wood.json"),
               "--material", "sim"])
    assert rc == 0
    for name in ("wood_c0.json", "wood_c1.json", "wood_c0.png", "wood_summary.csv", "wood_family.png"):
        assert (tmp_path / "prof" / name).exists(), name


def test_round_trip_light_end_coupon():
    """A --gray-range coupon (levels packed into 150..255) measures and fits like any other."""
    from lasercal.target import levels_in_range

    values = levels_in_range(16, 150, 255).tolist()
    layout = build_layout(TargetSpec(levels=16, values=values, speeds_mm_s=[200], powers_pct=[50],
                                     lines_per_cm=100))
    img, truth = simulate(layout, MATERIALS["basswood"], get_camera("scan"), seed=4)
    (r,) = measure_image(img, layout)[0]
    g = np.array([p["level"] for p in r.patches], float)
    fit = fit_curve(g, np.array([p["L"] for p in r.patches]), r.settings, r.index)
    Lt = np.array(truth["coupons"][0]["L_true"])
    gi = np.arange(150, 256)
    assert np.abs(fit.forward(gi) - Lt[gi]).max() < 1.5


XCS_LIKE = dict(xcs_floor_pct=20, xcs_white_cutoff=251)  # as measured on real XCS burns
DENSE_WHITE = np.array([0, 21, 41, 62, 83, 104, 124, 145, 166, 187, 207, 228,
                        230, 232, 235, 237, 239, 241, 244, 246, 248, 250, 253, 255], float)


def test_light_gap_is_detected_and_never_targeted():
    from lasercal.simulate import get_material

    m = get_material("basswood", **XCS_LIKE)
    L = m.true_curve(128, 60, 100, DENSE_WHITE) + 0.4 * np.random.default_rng(1).standard_normal(DENSE_WHITE.size)
    fit = fit_curve(DENSE_WHITE, L)
    gap = fit.light_gap
    assert gap and gap["g_floor"] == 250 and gap["g_white"] == 253
    floor = m.true_curve(128, 60, 100, [250])[0]
    assert abs(gap["L_floor"] - floor) < 1.5 and gap["L_white"] > 98
    assert abs(fit.L_max - gap["L_floor"]) < 1e-6  # usable range stops at the lightest burn
    assert fit.g_hi <= 250 + 1e-6
    assert fit.lut[255] == 255 and fit.lut[254] <= 250 + 1e-6
    f = fit.forward(np.arange(256))
    assert not np.any((f > gap["L_floor"] + 0.5) & (f < gap["L_white"] - 0.5))  # nothing inside the gap
    assert any("no measured tones between" in w for w in fit.warnings)
    prof = profile_from_fit(fit)
    assert prof["light_gap"]["g_white"] == 253


def test_no_light_gap_on_a_smooth_material():
    for speed, power in ((100, 30), (200, 50), (400, 60)):
        g, L, _ = synth(speed=speed, power=power)
        assert fit_curve(g, L).light_gap is None
