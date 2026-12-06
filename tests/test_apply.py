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
