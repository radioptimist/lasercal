import numpy as np
import pytest
from PIL import Image

from lasercal import color
from lasercal.apply import (
    ToneOptions,
    correct,
    load_luminance,
    output_size_px,
    resize_linear,
    run,
    tone_map,
)
from lasercal.fit import fit_curve
from lasercal.profile import profile_from_fit
from lasercal.simulate import MATERIALS
from lasercal.target import patch_levels


def make_profile(material="basswood", speed=200, power=50, lpc=100, noise=0.3, seed=0):
    m = MATERIALS[material]
    g = np.repeat(patch_levels(32), 2).astype(float)
    L = m.true_curve(speed, power, lpc, g) + noise * np.random.default_rng(seed).standard_normal(g.size)
    fit = fit_curve(g, L, {"speed_mm_s": speed, "power_pct": power, "lines_per_cm": lpc}, 0)
    return profile_from_fit(fit), m


def engraved_L(m, gray, speed, power, lpc):
    """What the material really does: per-pixel truth, area-averaged in reflectance."""
    L = m.true_curve(speed, power, lpc, gray.astype(float))
    return color.y_to_lstar(color.lstar_to_y(L).mean(axis=0))


def test_load_luminance_alpha_gray16_and_exif(tmp_path):
    rgba = np.zeros((4, 6, 4), np.uint8)
    rgba[..., 3] = 0  # fully transparent black -> white (no burn)
    rgba[0, 0] = [0, 0, 0, 255]
    Image.fromarray(rgba, "RGBA").save(tmp_path / "a.png")
    Y = load_luminance(tmp_path / "a.png")
    assert Y[0, 0] == pytest.approx(0.0) and np.allclose(Y.ravel()[1:], 1.0)

    g16 = (np.linspace(0, 65535, 12).reshape(3, 4)).astype(np.uint16)
    Image.fromarray(g16).save(tmp_path / "g.png")
    Y = load_luminance(tmp_path / "g.png")
    assert Y.shape == (3, 4) and Y[0, 0] == pytest.approx(0) and Y[-1, -1] == pytest.approx(1)

    im = Image.fromarray(np.full((10, 20, 3), 128, np.uint8))
    exif = im.getexif()
    exif[0x0112] = 6  # rotate 90 CW on display
    im.save(tmp_path / "r.jpg", exif=exif)
    assert load_luminance(tmp_path / "r.jpg").shape == (20, 10)


def test_resize_happens_in_linear_light():
    checker = np.indices((64, 64)).sum(axis=0) % 2  # 0/1 pixels = black/white
    small = resize_linear(checker.astype(np.float32), 8, 8)
    assert np.allclose(small, 0.5, atol=0.01)  # half the light...
    assert color.y_to_lstar(small.mean()) == pytest.approx(76.07, abs=0.3)  # ...is L* 76, not 50


def test_output_size_keeps_aspect():
    assert output_size_px((300, 400), 10, 100, None) == (1000, 750, 100.0, 75.0)
    assert output_size_px((300, 400), 10, None, 30) == (400, 300, 40.0, 30.0)


@pytest.mark.parametrize("speed, power", [(100, 30), (200, 50), (400, 60)])
def test_corrected_ramp_engraves_linear(speed, power):
    """Handoff verification #1b: a linear ramp, corrected, engraves linear in L*."""
    prof, m = make_profile(speed=speed, power=power)
    steps = 16
    t = np.repeat(np.linspace(0, 1, steps), 40)[None, :].repeat(200, axis=0)
    gray, _, _ = correct(t, prof, dither=True, seed=1)
    L = engraved_L(m, gray, speed, power, 100).reshape(steps, 40).mean(axis=1)
    ur = prof["usable_range"]
    want = ur["L_min"] + (ur["L_max"] - ur["L_min"]) * np.linspace(0, 1, steps)
    r2 = 1 - np.sum((L - want) ** 2) / np.sum((want - want.mean()) ** 2)
    assert r2 > 0.999
    assert np.abs(L - want).max() < 1.2

    # Without correction (image gray codes straight to XCS) it is far from linear.
    naive = np.round(color.lstar_to_gray8(100 * t)).astype(np.uint8)
    Ln = engraved_L(m, naive, speed, power, 100).reshape(steps, 40).mean(axis=1)
    assert np.abs(Ln - want).max() > 8


def test_dither_removes_quantisation_bias_and_keeps_white_clean():
    prof, _ = make_profile()
    t = np.linspace(0, 1, 2001)[None, :].repeat(400, axis=0)
    gq, g, _ = correct(t, prof, dither=True, seed=3)
    interior = t[0] < 1
    bias = gq[:, interior].mean(axis=0) - g[0, interior]
    assert np.abs(bias).max() < 0.15  # vs up to 0.5 without dither
    assert np.all(gq[:, ~interior] == 255)
    gq2, _, _ = correct(t, prof, dither=True, seed=3)
    assert np.array_equal(gq, gq2)
    nod, _, _ = correct(t, prof, dither=False)
    assert np.abs(nod[:, interior].mean(axis=0) - g[0, interior]).max() > 0.4


def test_lightening_profile():
    prof, _ = make_profile("slate", speed=150, power=50)
    gray, _, _ = correct(np.array([[0.0, 0.5, 1.0]]), prof, dither=False)
    assert gray[0, 0] == 255  # darkest tone = unburned slate
    assert gray[0, 2] < gray[0, 1] < 255


def test_tone_options():
    L = np.linspace(0, 100, 101)
    assert np.allclose(tone_map(L, ToneOptions(black=20, white=80)), np.clip((L - 20) / 60, 0, 1))
    assert np.allclose(tone_map(L, ToneOptions(gamma=2.0)), (L / 100) ** 2)
    t = tone_map(np.r_[np.full(10, 30.0), np.linspace(30, 70, 1000), np.full(10, 70.0)], ToneOptions(auto_levels=True))
    assert t.min() == 0 and t.max() == 1


def test_cli_run(tmp_path):
    prof, _ = make_profile()
    import json

    (tmp_path / "p.json").write_text(json.dumps(prof))
    rgb = (np.random.default_rng(0).random((60, 90, 3)) * 255).astype(np.uint8)
    Image.fromarray(rgb).save(tmp_path / "in.png")
    res, _ = run(tmp_path / "in.png", tmp_path / "p.json", tmp_path / "out.png", preview=tmp_path / "prev.png",
                 width_mm=45)
    out = Image.open(tmp_path / "out.png")
    assert out.mode == "L" and out.size == (450, 300)
    assert out.info["dpi"][0] == pytest.approx(254, abs=0.1)
    assert (tmp_path / "prev.png").exists()
    assert res.width_mm == pytest.approx(45) and res.height_mm == pytest.approx(30)


def test_light_gap_white_stays_bare_and_the_rest_is_linear():
    from lasercal.simulate import get_material

    m = get_material("basswood", xcs_floor_pct=20, xcs_white_cutoff=251)
    vals = np.array([0, 21, 41, 62, 83, 104, 124, 145, 166, 187, 207, 228,
                     230, 232, 235, 237, 239, 241, 244, 246, 248, 250, 253, 255], float)
    g = np.repeat(vals, 2)
    L = m.true_curve(128, 60, 100, g) + 0.3 * np.random.default_rng(0).standard_normal(g.size)
    prof = profile_from_fit(fit_curve(g, L, {"speed_mm_s": 128, "power_pct": 60, "lines_per_cm": 100}, 0))
    gap = prof["light_gap"]
    assert gap

    steps = 12
    t = np.repeat(np.linspace(0, 1, steps), 40)[None, :].repeat(200, axis=0)
    gray, _, _ = correct(t, prof, dither=True, seed=2)
    assert np.all(gray[:, -40:] == 255)  # pure white: bare
    assert gray[:, :-40].max() <= gap["g_floor"] + 1  # everything else stays in the burnable range
    Lout = engraved_L(m, gray, 128, 60, 100).reshape(steps, 40).mean(axis=1)
    ur = prof["usable_range"]
    want = ur["L_min"] + (ur["L_max"] - ur["L_min"]) * np.linspace(0, 1, steps)
    # The simulated XCS floor puts a sharp corner in the curve at gray ~170, between
    # measured levels 166 and 187; the smooth fit rounds it by up to ~2 L* there.
    assert np.abs(Lout[:-1] - want[:-1]).max() < 2.5
    assert Lout[-1] > 98


# --------------------------------------------------------------------------
# Light gap bridged by a dither ladder
# --------------------------------------------------------------------------

LADDER = {"dot_gray": 240, "coverage": [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.65, 1.0],
          "L": [100.0, 97.7, 95.6, 86.8, 67.8, 53.2, 43.5, 37.8]}


def gap_profile():
    """Real-shaped 32 mm/s maple curve: power reaches L* 39, then a jump to bare wood."""
    from lasercal.fit import fit_ladder
    from lasercal.target import patch_levels as pl

    g = pl(24).astype(float)
    L = np.where(g >= 250, 99.7, np.interp(g, [0, 111, 133, 244], [2.5, 4.8, 24.7, 39.0]))
    fit = fit_curve(g, L, {"speed_mm_s": 32, "power_pct": 30, "lines_per_cm": 100}, 26)
    rows = [(255, 0.0, 100.0)] + [(240, c, L_) for c, L_ in zip(LADDER["coverage"][1:], LADDER["L"][1:])]
    return profile_from_fit(fit, ladder=fit_ladder(rows))


def test_fit_ladder_is_monotone_and_uses_lightest_dot():
    from lasercal.fit import fit_ladder, ladder_coverage

    rows = [(255, 0, 100.0), (240, 0.1, 96.0), (240, 0.2, 97.0), (240, 0.5, 60.0), (240, 1.0, 40.0),
            (0, 0.5, 20.0), (0, 1.0, 3.0)]
    lad = fit_ladder(rows)
    assert lad["dot_gray"] == 240 and lad["coverage"] == [0.0, 0.1, 0.2, 0.5, 1.0]
    assert np.all(np.diff(lad["L"]) <= 0)  # 96 then 97 pooled to 96.5
    assert lad["L"][1] == pytest.approx(96.5)
    assert ladder_coverage(lad, 50.0) == pytest.approx(0.5 + 0.5 * 10 / 20)
    assert fit_ladder([(240, 0.5, 60.0)]) is None  # no bare reference


def test_error_diffusion_respects_fixed_pixels():
    from lasercal.dither import error_diffusion

    cov = np.full((40, 60), 0.3)
    fixed_off = np.zeros_like(cov, bool)
    fixed_off[:, 30:] = True
    m = error_diffusion(cov, fixed_off=fixed_off)
    assert not m[:, 30:].any()
    assert m[:, :30].mean() == pytest.approx(0.3, abs=0.02)


def test_ladder_bridges_the_light_gap():
    prof = gap_profile()
    assert prof["dither_ladder"]["dot_gray"] == 240
    assert not any(w.startswith("no measured tones between") for w in prof["warnings"])
    # Uniform strips of desired lightness across the whole range.
    ts = np.linspace(0, 1, 11)
    t = np.repeat(ts, 60)[None, :].repeat(80, axis=0)
    from lasercal.apply import correct_with_ladder
    from lasercal.fit import ladder_coverage

    gray, _, L_target, L_pred, dotted = correct_with_ladder(t, prof, seed=1)
    gap = prof["light_gap"]
    for i, tv in enumerate(ts):
        strip = gray[:, i * 60 + 5:(i + 1) * 60 - 5]
        Lt = prof["usable_range"]["L_min"] + (100.0 - prof["usable_range"]["L_min"]) * tv
        if tv == 1.0:
            assert np.all(strip == 255)  # pure white stays bare
        elif Lt > gap["L_floor"]:
            assert set(np.unique(strip)) <= {240, 255}
            assert (strip == 240).mean() == pytest.approx(float(ladder_coverage(prof["dither_ladder"], Lt)), abs=0.03)
        else:
            assert np.all(strip < 250) and not dotted[:, i * 60 + 5].any()
    assert L_target.max() == pytest.approx(100.0)


def test_apply_cli_uses_ladder_and_can_skip_it(tmp_path):
    import json

    from lasercal.cli import main

    (tmp_path / "p.json").write_text(json.dumps(gap_profile()))
    ramp = np.tile(np.linspace(0, 255, 200), (40, 1)).astype(np.uint8)
    Image.fromarray(ramp).save(tmp_path / "r.png")
    args = ["apply", "--image", str(tmp_path / "r.png"), "--profile", str(tmp_path / "p.json"), "--width-mm", "20"]
    assert main(args + ["--out", str(tmp_path / "a.png"), "--preview", str(tmp_path / "prev.png")]) == 0
    a = np.asarray(Image.open(tmp_path / "a.png"))
    assert (a == 240).mean() > 0.2 and (tmp_path / "prev.png").exists()
    assert main(args + ["--out", str(tmp_path / "b.png"), "--no-ladder"]) == 0
    b = np.asarray(Image.open(tmp_path / "b.png"))
    assert np.all(b[:, -1] == 255) and (b[:, 150:190] > 246).mean() < 0.01  # gap tones burn at the floor
