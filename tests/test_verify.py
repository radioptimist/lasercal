import json

import numpy as np
import pytest

from lasercal.cli import main
from lasercal.fit import fit_curve
from lasercal.measure import measure_image
from lasercal.profile import profile_from_fit
from lasercal.simulate import get_camera, get_material, simulate
from lasercal.target import TargetSpec, build_layout, patch_levels, render_patch_bitmap
from lasercal.verify import analyse_wedge, make_verify_target, wedge_values

SPEED, POWER, LPC = 200, 60, 100
CAM = dict(width_px=2000, height_px=1500)


def calibrated_profile(material):
    """A profile as 'fit' would produce it from a clean calibration of ``material``."""
    g = np.repeat(patch_levels(32), 2).astype(float)
    L = material.true_curve(SPEED, POWER, LPC, g) + 0.3 * np.random.default_rng(0).standard_normal(g.size)
    fit = fit_curve(g, L, {"speed_mm_s": SPEED, "power_pct": POWER, "lines_per_cm": LPC}, 4)
    return profile_from_fit(fit, {"material": "basswood (sim)"})


def check(layout, material, seed):
    img, _ = simulate(layout, material, get_camera("phone", **CAM), seed=seed)
    results, _ = measure_image(img, layout)
    assert len(results) == 1 and results[0].index == 60
    assert results[0].qr_hash_ok
    return analyse_wedge(results[0].patches, layout)


def test_wedge_values():
    prof = calibrated_profile(get_material("basswood"))
    t, g, L = wedge_values(prof, 16)
    ur = prof["usable_range"]
    assert np.allclose(L, ur["L_min"] + t * (ur["L_max"] - ur["L_min"]))
    assert g[-1] == 255 and np.all(np.diff(g) > 0)
    assert g[0] == pytest.approx(ur["g_min"], abs=0.01)


def test_fractional_patches_are_dithered_to_their_mean():
    spec = TargetSpec(values=[10.0, 100.25, 180.5, 255.0], t_values=[0, 0.3, 0.6, 1], repeats=1, first_index=7,
                      speeds_mm_s=[SPEED], powers_pct=[POWER])
    layout = build_layout(spec)
    assert [m["id"] for m in layout["frame"]["markers"]] == [28, 29, 30, 31]
    bmp = render_patch_bitmap(layout).astype(float)
    ppm = spec.px_per_mm
    for p in layout["block"]["patches"]:
        x, y, w, h = p["rect"]
        px = bmp[round(y * ppm): round((y + h) * ppm), round(x * ppm): round((x + w) * ppm)]
        assert px.mean() == pytest.approx(p["level"], abs=0.06)
        if float(p["level"]).is_integer():
            assert px.std() == 0
        else:
            assert px.std() > 0.2
        assert "t" in p


def test_calibrated_material_passes(tmp_path):
    m = get_material("basswood")
    layout = make_verify_target(calibrated_profile(m), tmp_path / "v.svg", steps=12)
    rep = check(layout, m, seed=1)
    assert rep.passed, rep.summary()
    assert rep.max_abs < 1.0 and rep.r2 > 0.999 and abs(rep.slope - 1) < 0.02


def test_drifted_material_fails(tmp_path):
    original = get_material("basswood")
    drifted = get_material("basswood", E0=original.E0 * 1.3)  # a less sensitive board
    prof = calibrated_profile(original)
    layout = make_verify_target(prof, tmp_path / "v.svg", steps=12)
    rep = check(layout, drifted, seed=2)
    assert not rep.passed and rep.max_abs > 6
    assert rep.slope < 0.95 and "range scaled" in rep.diagnosis[0]


def test_offset_and_shape_diagnosis():
    prof = calibrated_profile(get_material("basswood"))
    t, g, L = wedge_values(prof, 8)
    layout = build_layout(
        TargetSpec(levels=8, repeats=2, values=g.tolist(), t_values=t.tolist(), first_index=60),
        {"verify": {"profile": prof}},
    )

    def patches(fn):
        return [{"patch_id": p["id"], "level": p["level"], "L": fn(p["t"]) + (0.2 if p["id"] % 2 else -0.2)}
                for p in layout["block"]["patches"]]

    ur = prof["usable_range"]
    target = lambda t: ur["L_min"] + t * (ur["L_max"] - ur["L_min"])  # noqa: E731
    rep = analyse_wedge(patches(lambda t: target(t) + 4.0), layout)
    assert not rep.passed and "offset" in rep.diagnosis[0]
    rep = analyse_wedge(patches(lambda t: target(t) + 6.0 * np.sin(np.pi * t) ** 8), layout)
    assert not rep.passed and "shape" in rep.diagnosis[0]
    rep = analyse_wedge(patches(target), layout)
    assert rep.passed and not rep.diagnosis


def test_cli_make_and_check(tmp_path):
    prof = calibrated_profile(get_material("basswood"))
    (tmp_path / "p.json").write_text(json.dumps(prof))
    assert main(["verify", "make", "--profile", str(tmp_path / "p.json"), "--out", str(tmp_path / "v.svg"),
                 "--steps", "10"]) == 0
    assert main(["simulate", "--layout", str(tmp_path / "v.layout.json"), "--out", str(tmp_path / "photo.png"),
                 "--capture", "scan"]) == 0
    assert main(["verify", "check", "--image", str(tmp_path / "photo.png"), "--layout",
                 str(tmp_path / "v.layout.json"), "--out", str(tmp_path / "rep.png")]) == 0
    summary = json.loads((tmp_path / "rep.json").read_text())["summary"]
    assert summary["passed"] is True
    assert (tmp_path / "rep.png").exists()


def test_light_gap_profile_verifies(tmp_path):
    xcs = get_material("basswood", xcs_floor_pct=20, xcs_white_cutoff=251)
    vals = np.array([0, 21, 41, 62, 83, 104, 124, 145, 166, 187, 207, 228,
                     230, 232, 235, 237, 239, 241, 244, 246, 248, 250, 253, 255], float)
    g = np.repeat(vals, 2)
    L = xcs.true_curve(SPEED, POWER, LPC, g) + 0.3 * np.random.default_rng(0).standard_normal(g.size)
    prof = profile_from_fit(fit_curve(g, L, {"speed_mm_s": SPEED, "power_pct": POWER, "lines_per_cm": LPC}, 4))
    assert prof["light_gap"]
    layout = make_verify_target(prof, tmp_path / "v.svg", steps=10)
    rep = check(layout, xcs, seed=4)
    assert rep.passed, rep.summary()
