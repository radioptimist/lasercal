import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from lasercal.target import (
    TargetSpec,
    arrange_levels,
    build_layout,
    parse_qr_payload,
    patch_levels,
    render_sheet,
    write_target,
)


def test_levels_include_endpoints():
    v = patch_levels(32)
    assert v[0] == 0 and v[-1] == 255 and len(np.unique(v)) == 32


def test_arrangement_counts_and_no_adjacent_repeats():
    g = arrange_levels(32, 2, seed=0)
    vals, counts = np.unique(g, return_counts=True)
    assert set(vals) == set(patch_levels(32))
    assert counts.min() >= 2
    assert not (g[:, 1:] == g[:, :-1]).any()
    assert not (g[1:, :] == g[:-1, :]).any()


def test_arrangement_is_seeded():
    assert np.array_equal(arrange_levels(16, 2, 5), arrange_levels(16, 2, 5))
    assert not np.array_equal(arrange_levels(16, 2, 5), arrange_levels(16, 2, 6))


def test_layout_is_deterministic():
    a = build_layout(TargetSpec(speeds_mm_s=[100, 200], powers_pct=[50]))
    b = build_layout(TargetSpec(speeds_mm_s=[100, 200], powers_pct=[50]))
    assert a["layout_hash"] == b["layout_hash"]
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_patches_inside_coupon_and_disjoint_from_fiducials():
    layout = build_layout(TargetSpec())
    g = layout["coupon"]
    W, H = g["size_mm"]

    def overlap(r1, r2):
        return not (r1[0] + r1[2] <= r2[0] or r2[0] + r2[2] <= r1[0] or r1[1] + r1[3] <= r2[1] or r2[1] + r2[3] <= r1[1])

    others = [m["rect"] for m in g["markers"]] + [g["qr_rect"], g["label_rect"]]
    for p in g["patches"]:
        x, y, w, h = p["rect"]
        assert 0 <= x and x + w <= W and 0 <= y and y + h <= H
        assert not any(overlap(p["rect"], o) for o in others)


def test_rendered_sheet_markers_and_qr_decode(tmp_path):
    spec = TargetSpec(levels=16, speeds_mm_s=[100, 300], powers_pct=[40, 80], lines_per_cm=100)
    layout = write_target(spec, tmp_path / "sheet")
    img = render_sheet(layout, px_per_mm=8)
    img = cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)

    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250))
    _, ids, _ = det.detectMarkers(img)
    assert ids is not None
    assert sorted(ids.ravel().tolist()) == list(range(16))

    cp = layout["coupons"][3]
    ox, oy = cp["offset_mm"]
    W, H = layout["coupon"]["size_mm"]
    crop = img[40 + int(oy * 8) : 40 + int((oy + H) * 8), 40 + int(ox * 8) : 40 + int((ox + W) * 8)]
    text, _, _ = cv2.QRCodeDetector().detectAndDecode(crop)
    info = parse_qr_payload(text)
    assert info["index"] == 3 and info["layout_hash"] == layout["layout_hash"]
    assert layout["coupons"][3]["settings"] == {"speed_mm_s": 300, "power_pct": 80, "lines_per_cm": 100}


def test_sweep_over_speed_and_lines_per_cm():
    layout = build_layout(TargetSpec(speeds_mm_s=[100, 200, 400], powers_pct=[60], lines_per_cm=[80, 140]))
    settings = [(c["settings"]["speed_mm_s"], c["settings"]["lines_per_cm"]) for c in layout["coupons"]]
    assert settings == [(100, 80), (200, 80), (400, 80), (100, 140), (200, 140), (400, 140)]
    W, H = layout["coupon"]["size_mm"]
    assert layout["sheet_size_mm"][0] == pytest.approx(3 * W + 2 * layout["spec"]["sheet_gap_mm"])
    assert layout["sheet_size_mm"][1] == pytest.approx(2 * H + layout["spec"]["sheet_gap_mm"])


def test_default_coupon_is_compact():
    W, H = build_layout(TargetSpec())["coupon"]["size_mm"]
    assert W * H < 3500  # mm^2; the original 32-level, 8 mm design was ~11,500


def test_svg_is_valid_and_mm_sized(tmp_path):
    layout = write_target(TargetSpec(speeds_mm_s=[100, 200]), tmp_path / "t.svg")
    root = ET.parse(layout["_paths"]["svg"]).getroot()
    assert root.attrib["width"].endswith("mm")
    ns = {"s": "http://www.w3.org/2000/svg"}
    assert len(root.findall("s:image", ns)) == 2
    assert root.find("s:g[@id='fiducials']", ns) is not None


def test_too_many_coupons():
    with pytest.raises(ValueError):
        build_layout(TargetSpec(speeds_mm_s=list(range(1, 9)), powers_pct=list(range(1, 9))))


def test_levels_in_range():
    from lasercal.target import levels_in_range

    v = levels_in_range(20, 230, 255)
    assert v[0] == 230 and v[-1] == 255 and len(np.unique(v)) == 20
    with pytest.raises(ValueError, match="distinct grays"):
        levels_in_range(10, 250, 255)
    with pytest.raises(ValueError):
        levels_in_range(5, 200, 100)


def test_cli_gray_range(tmp_path):
    import json as _json

    from lasercal.cli import main

    assert main(["target", "--out", str(tmp_path / "t.svg"), "--gray-range", "200,255", "--levels", "12"]) == 0
    layout = _json.loads((tmp_path / "t.layout.json").read_text())
    levels = sorted({p["level"] for p in layout["coupon"]["patches"]})
    assert levels[0] == 200 and levels[-1] == 255 and len(levels) == 12
    assert main(["target", "--out", str(tmp_path / "u.svg"), "--gray-range", "250,255"]) == 2  # too narrow


def test_cli_first_coupon(tmp_path):
    import json as _json

    from lasercal.cli import main

    assert main(["target", "--out", str(tmp_path / "b.svg"), "--speeds", "128,256", "--powers", "30,60",
                 "--first-coupon", "3"]) == 0
    layout = _json.loads((tmp_path / "b.layout.json").read_text())
    assert [c["index"] for c in layout["coupons"]] == [3, 4, 5, 6]
    assert layout["coupons"][0]["marker_ids"] == [12, 13, 14, 15]
    assert main(["target", "--out", str(tmp_path / "c.svg"), "--speeds", "1,2,3", "--first-coupon", "60"]) == 2


def test_cli_values(tmp_path):
    import json as _json

    from lasercal.cli import main

    grays = "0,60,120,180,230,240,248,255"
    assert main(["target", "--out", str(tmp_path / "v.svg"), "--values", grays]) == 0
    layout = _json.loads((tmp_path / "v.layout.json").read_text())
    assert sorted({p["level"] for p in layout["coupon"]["patches"]}) == [0, 60, 120, 180, 230, 240, 248, 255]
    assert layout["spec"]["levels"] == 8
    assert main(["target", "--out", str(tmp_path / "d.svg"), "--values", "0,10,10"]) == 2
    assert main(["target", "--out", str(tmp_path / "e.svg"), "--values", "0,10", "--gray-range", "0,255"]) == 2
