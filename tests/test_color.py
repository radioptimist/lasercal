import numpy as np

from lasercal import color


def test_srgb_roundtrip():
    c = np.linspace(0, 1, 1001)
    assert np.allclose(color.linear_to_srgb(color.srgb_to_linear(c)), c, atol=1e-12)


def test_lab_roundtrip():
    rng = np.random.default_rng(0)
    rgb = rng.random((500, 3))
    lab = color.srgb_to_lab(rgb)
    assert np.allclose(color.lab_to_srgb(lab), rgb, atol=1e-9)


def test_white_and_black():
    lab = color.srgb_to_lab(np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(lab[0], [100, 0, 0], atol=1e-4)
    assert np.allclose(lab[1], [0, 0, 0], atol=1e-6)


def test_known_value():
    # sRGB 50% gray (128/255) is L* ~ 53.585
    assert abs(color.gray8_to_lstar(128) - 53.585) < 0.01


def test_lstar_y_roundtrip_and_monotone():
    L = np.linspace(0, 100, 501)
    assert np.allclose(color.y_to_lstar(color.lstar_to_y(L)), L, atol=1e-9)
    assert np.all(np.diff(color.lstar_to_gray8(L)) > 0)
