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


def test_arrangement_reserves_number_cell():
    g = arrange_levels(16, 1, seed=0, reserve_first=True)
    assert g[0, 0] == -1
    assert set(np.unique(g[g >= 0])) == set(patch_levels(16))


def _overlap(r1, r2):
    return not (r1[0] + r1[2] <= r2[0] or r2[0] + r2[2] <= r1[0] or r1[1] + r1[3] <= r2[1] or r2[1] + r2[3] <= r1[1])


def test_blocks_inside_sheet_and_clear_of_fiducials():
    layout = build_layout(TargetSpec(speeds_mm_s=[64, 128, 256], powers_pct=[60, 30]))
    W, H = layout["sheet_size_mm"]
    frame, block = layout["frame"], layout["block"]
    fiducials = [m["rect"] for m in frame["markers"]] + [frame["qr_rect"]]
    nx, ny, nw, nh = block["number_rect"]
    for cp in layout["coupons"]:
        ox, oy = cp["offset_mm"]
        for p in block["patches"]:
            x, y, w, h = p["rect"]
            r = [ox + x, oy + y, w, h]
            assert 0 <= r[0] and r[0] + w <= W and 0 <= r[1] and r[1] + h <= H
            assert not any(_overlap(r, f) for f in fiducials)
            assert not _overlap(p["rect"], block["number_rect"])


def test_rendered_sheet_markers_and_qr_decode(tmp_path):
    spec = TargetSpec(levels=16, speeds_mm_s=[100, 300], powers_pct=[40, 80], lines_per_cm=100, first_index=3)
    layout = write_target(spec, tmp_path / "sheet")
    img = render_sheet(layout, px_per_mm=8)
    img = cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)

    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250))
    _, ids, _ = det.detectMarkers(img)
    assert ids is not None
    assert sorted(ids.ravel().tolist()) == [12, 13, 14, 15]  # one frame per sheet, IDs 4*first..

    x, y, w, h = layout["frame"]["qr_rect"]
    crop = img[40 + int((y - 3) * 8) : 40 + int((y + h + 3) * 8), 40 + int((x - 3) * 8) : 40 + int((x + w + 3) * 8)]
    text, _, _ = cv2.QRCodeDetector().detectAndDecode(crop)
    info = parse_qr_payload(text)
    assert info["index"] == 3 and info["layout_hash"] == layout["layout_hash"]
    assert [c["index"] for c in layout["coupons"]] == [3, 4, 5, 6]
    assert layout["coupons"][3]["settings"] == {"speed_mm_s": 300, "power_pct": 80, "lines_per_cm": 100}


def test_sweep_over_speed_and_lines_per_cm():
    layout = build_layout(TargetSpec(speeds_mm_s=[100, 200, 400], powers_pct=[60], lines_per_cm=[80, 140]))
    settings = [(c["settings"]["speed_mm_s"], c["settings"]["lines_per_cm"]) for c in layout["coupons"]]
    assert settings == [(100, 80), (200, 80), (400, 80), (100, 140), (200, 140), (400, 140)]
    bw, bh = layout["block"]["size_mm"]
    step = layout["spec"]["sheet_gap_mm"]
    offs = [c["offset_mm"] for c in layout["coupons"]]
    assert offs[1][0] - offs[0][0] == pytest.approx(bw + step)  # columns = speeds
    assert offs[3][1] - offs[0][1] == pytest.approx(bh + step)  # rows = lines/cm


def test_shared_frame_saves_material():
    W, H = build_layout(TargetSpec(speeds_mm_s=[64, 128, 256], powers_pct=[60, 30]))["sheet_size_mm"]
    assert W * H < 9000  # mm^2 for 6 settings; per-coupon fiducials needed ~21,700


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
    levels = sorted({p["level"] for p in layout["block"]["patches"]})
    assert levels[0] == 200 and levels[-1] == 255 and len(levels) == 12
    assert main(["target", "--out", str(tmp_path / "u.svg"), "--gray-range", "250,255"]) == 2  # too narrow


def test_cli_first_coupon(tmp_path):
    import json as _json

    from lasercal.cli import main

    assert main(["target", "--out", str(tmp_path / "b.svg"), "--speeds", "128,256", "--powers", "30,60",
                 "--first-coupon", "3"]) == 0
    layout = _json.loads((tmp_path / "b.layout.json").read_text())
    assert [c["index"] for c in layout["coupons"]] == [3, 4, 5, 6]
    assert [m["id"] for m in layout["frame"]["markers"]] == [12, 13, 14, 15]
    assert main(["target", "--out", str(tmp_path / "c.svg"), "--speeds", "1,2,3", "--first-coupon", "60"]) == 2


def test_cli_values(tmp_path):
    import json as _json

    from lasercal.cli import main

    grays = "0,60,120,180,230,240,248,255"
    assert main(["target", "--out", str(tmp_path / "v.svg"), "--values", grays]) == 0
    layout = _json.loads((tmp_path / "v.layout.json").read_text())
    assert sorted({p["level"] for p in layout["block"]["patches"]}) == [0, 60, 120, 180, 230, 240, 248, 255]
    assert layout["spec"]["levels"] == 8
    assert main(["target", "--out", str(tmp_path / "d.svg"), "--values", "0,10,10"]) == 2
    assert main(["target", "--out", str(tmp_path / "e.svg"), "--values", "0,10", "--gray-range", "0,255"]) == 2


def test_dither_sheet_patches_and_coverage():
    from lasercal.target import DITHER_COVERAGES, render_patch_bitmap

    layout = build_layout(TargetSpec(speeds_mm_s=[128], dither_dots=[240, 0]))
    patches = layout["block"]["patches"]
    kinds = {(p["level"], p["coverage"]) for p in patches}
    assert (255, 0.0) in kinds  # one all-bare reference
    assert {(240, c) for c in DITHER_COVERAGES if c > 0} <= kinds
    assert {(0, c) for c in DITHER_COVERAGES if c > 0} <= kinds
    bmp = render_patch_bitmap(layout)
    ppm = layout["spec"]["px_per_mm"]
    for p in patches:
        x, y, w, h = p["rect"]
        px = bmp[round(y * ppm):round((y + h) * ppm), round(x * ppm):round((x + w) * ppm)]
        assert (px < 255).mean() == pytest.approx(p["coverage"], abs=0.02)
        assert set(np.unique(px)) <= {p["level"], 255}  # only dot gray and bare


def test_dither_options_dont_change_ordinary_layouts():
    a = build_layout(TargetSpec(speeds_mm_s=[100.0, 200.0], powers_pct=[60.0]))
    assert "dither_dots" not in a["spec"] and "dither_coverages" not in a["spec"]


def test_cli_dither(tmp_path):
    import json as _json

    from lasercal.cli import main

    assert main(["target", "--out", str(tmp_path / "d.svg"), "--speeds", "128", "--dither-dots", "240",
                 "--dither-coverages", "0,25,50,100"]) == 0
    layout = _json.loads((tmp_path / "d.layout.json").read_text())
    assert sorted({(p["level"], p["coverage"]) for p in layout["block"]["patches"]}) == \
        [(240, 0.25), (240, 0.5), (240, 1.0), (255, 0.0)]
    assert main(["target", "--out", str(tmp_path / "e.svg"), "--dither-dots", "240", "--values", "0,128"]) == 2


def test_dither_endpoints_always_present():
    """Bare and solid references are on every dither sheet, even if the coverages omit them."""
    layout = build_layout(TargetSpec(speeds_mm_s=[32], dither_dots=[240], dither_coverages=[0.05, 0.5], repeats=2))
    kinds = [(p["level"], p["coverage"]) for p in layout["block"]["patches"]]
    assert {(255, 0.0), (240, 0.05), (240, 0.5), (240, 1.0)} == set(kinds)
    assert kinds.count((255, 0.0)) >= 2  # repeated like everything else


def test_default_dither_sheet_layout_unchanged():
    """The burned dither sheet (layout 50a4ef29) must still measure with a freshly generated layout."""
    spec = TargetSpec(speeds_mm_s=[64.0, 128.0, 256.0], powers_pct=[30.0], lines_per_cm=[100.0], first_index=20,
                      dither_dots=[240.0, 0.0])
    assert build_layout(spec)["layout_hash"] == "50a4ef29"


def test_calibration_sheet_with_dither_ladder():
    from lasercal.target import LADDER_COVERAGES, render_patch_bitmap

    layout = build_layout(TargetSpec(levels=24, speeds_mm_s=[32], powers_pct=[30], lines_per_cm=100,
                                     dither_dots=[240], dither_with_levels=True))
    patches = layout["block"]["patches"]
    tone = [p for p in patches if "coverage" not in p]
    ladder = [p for p in patches if "coverage" in p]
    assert sorted({p["level"] for p in tone}) == patch_levels(24).tolist()
    assert {(p["level"], p["coverage"]) for p in ladder} == \
        {(255, 0.0)} | {(240, c) for c in LADDER_COVERAGES if c > 0}
    assert layout["spec"]["dither_with_levels"] is True
    bmp = render_patch_bitmap(layout)
    ppm = layout["spec"]["px_per_mm"]
    for p in patches:
        x, y, w, h = p["rect"]
        px = bmp[round(y * ppm):round((y + h) * ppm), round(x * ppm):round((x + w) * ppm)]
        if "coverage" in p:
            assert (px < 255).mean() == pytest.approx(p["coverage"], abs=0.02)
        else:
            assert np.all(px == p["level"])


def test_cli_dither_ladder(tmp_path):
    import json as _json

    from lasercal.cli import main

    assert main(["target", "--out", str(tmp_path / "c.svg"), "--speeds", "32", "--levels", "8",
                 "--dither-ladder", "240", "--dither-coverages", "10,40"]) == 0
    layout = _json.loads((tmp_path / "c.layout.json").read_text())
    kinds = {(p["level"], p.get("coverage")) for p in layout["block"]["patches"]}
    assert kinds == {(g, None) for g in patch_levels(8).tolist()} | {(255, 0.0), (240, 0.1), (240, 0.4), (240, 1.0)}
    assert main(["target", "--out", str(tmp_path / "e.svg"), "--dither-dots", "0", "--dither-ladder", "240"]) == 2
