"""Command-line interface: ``lasercal <subcommand> ...``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.replace(" ", "").split(",") if x]


def cmd_target(a: argparse.Namespace) -> int:
    from .target import TargetSpec, coupon_label, levels_in_range, write_target

    if a.gray_range and a.values:
        raise ValueError("use either --gray-range or --values, not both")
    if a.dither_dots and (a.gray_range or a.values):
        raise ValueError("a dither test sheet sets its own patches: don't combine --dither-dots with --values/--gray-range")
    if a.dither_dots and a.dither_ladder is not None:
        raise ValueError("use either --dither-dots (dither test sheet) or --dither-ladder (calibration sheet), not both")
    dots = _floats(a.dither_dots) if a.dither_dots else [a.dither_ladder] if a.dither_ladder is not None else None
    values = None
    if a.gray_range:
        lo, hi = _floats(a.gray_range)
        values = levels_in_range(a.levels, lo, hi).tolist()
    elif a.values:
        values = sorted(int(v) if v.is_integer() else v for v in _floats(a.values))
        if len(set(values)) != len(values):
            raise ValueError("--values contains duplicate grays")
    spec = TargetSpec(
        levels=len(values) if values else a.levels,
        values=values,
        repeats=a.repeats,
        patch_mm=a.patch_mm,
        gap_mm=a.gap_mm,
        marker_mm=a.marker_mm,
        quiet_mm=a.quiet_mm,
        qr=not a.no_qr,
        label=not a.no_label,
        seed=a.seed,
        first_index=a.first_coupon,
        dither_dots=dots,
        dither_with_levels=a.dither_ladder is not None,
        dither_coverages=[c / 100 for c in _floats(a.dither_coverages)] if a.dither_coverages else None,
        px_per_mm=a.px_per_mm,
        speeds_mm_s=_floats(a.speeds) if a.speeds else [None],
        powers_pct=_floats(a.powers) if a.powers else [None],
        lines_per_cm=_floats(a.lines_per_cm) if a.lines_per_cm else [None],
    )
    layout = write_target(spec, Path(a.out))
    sw, sh = layout["sheet_size_mm"]
    bw, bh = layout["block"]["size_mm"]
    p = layout["_paths"]
    n = len(layout["coupons"])
    print(f"Wrote {p['svg']}\n      {p['png']}\n      {p['layout']}")
    span = f" in gray {values[0]}..{values[-1]}" if values else ""
    npatch = len(layout["block"]["patches"])
    if spec.dither_with_levels:
        nlad = sum(1 for p in layout["block"]["patches"] if "coverage" in p)
        print(f"Layout {layout['layout_hash']}: {n} block(s), {spec.levels} levels{span} x {spec.repeats} repeat(s) "
              f"+ dither ladder of gray {a.dither_ladder:g} dots ({nlad} patches; {npatch} per block)")
    elif spec.dither_dots:
        print(f"Layout {layout['layout_hash']}: {n} block(s), dither test: dot grays "
              f"{', '.join(f'{d:g}' for d in spec.dither_dots)} mixed with bare wood ({npatch} patches per block)")
    if spec.dither_dots:
        print(f"Keep the image at {spec.px_per_mm:g} px/mm = your lines/cm / 10, so each pixel is one scan line.")
    else:
        print(f"Layout {layout['layout_hash']}: {n} block(s), {spec.levels} levels{span} x {spec.repeats} repeat(s)")
    print(f"Sheet size: {sw:g} x {sh:g} mm   (each block {bw:g} x {bh:g} mm)")
    first, last = layout["coupons"][0], layout["coupons"][-1]
    ids = [m["id"] for m in layout["frame"]["markers"]]
    print(f"Blocks #{first['index']}..#{last['index']}, sheet marker IDs {ids[0]}..{ids[-1]}. "
          "Sheets with different --first-coupon numbers can share one photo.")
    if spec.dither_dots:
        print("In XCS: set the sheet's size to exactly this. Don't scale it: the dither patterns only work at 1 pixel per line.")
    else:
        print("In XCS: set the sheet's size to exactly this (or scale it uniformly and note the factor).")
    if n > 1 or layout["coupons"][0]["settings"]["speed_mm_s"] is not None:
        print("Set each block's patch image (patches-N) to Grayscale with these settings:")
        for cp in layout["coupons"]:
            print(f"  {coupon_label(cp)}")
    return 0


def cmd_simulate(a: argparse.Namespace) -> int:
    from .simulate import run

    paths, truth = run(
        Path(a.layout),
        Path(a.out),
        material=a.material,
        capture_mode=a.capture,
        seed=a.seed,
        threshold_pct=a.threshold_pct,
        xcs_min_power_pct=a.xcs_min_power_pct,
        xcs_floor_pct=a.xcs_floor_pct,
        xcs_white_cutoff=a.xcs_white_cutoff,
        E0=a.e0,
        k=a.k,
        beta=a.beta,
        tau_s=a.tau_ms / 1000 if a.tau_ms is not None else None,
    )
    print(f"Wrote {paths['image']}\n      {paths['truth']}  (ground-truth curves + homography)")
    print(f"Material {truth['material']['name']!r}, capture {a.capture!r}. True relative L* at g = 0 / 128 / 255:")
    for c in truth["coupons"]:
        L = c["L_true"]
        print(
            f"  #{c['index']:<3} {c['speed_mm_s']:g} mm/s {c['power_pct']:g}% {c['lines_per_cm']:g} L/cm:  "
            f"{L[0]:5.1f} / {L[128]:5.1f} / {L[255]:5.1f}"
        )
    return 0


def cmd_measure(a: argparse.Namespace) -> int:
    from .measure import run

    results, markers, paths = run(
        Path(a.image),
        Path(a.layout),
        Path(a.out),
        debug=Path(a.debug) if a.debug else None,
        r=a.rect_px_per_mm,
        sample_frac=a.sample_frac,
        flat_degree=a.flat_degree,
        coupons=[int(x) for x in a.coupons.split(",")] if a.coupons else None,
    )
    if not results:
        print(f"Sheet not found ({len(markers)} of its 4 markers detected; 3 are needed). "
              "Check the layout file, and the markers in a --debug overlay.")
        return 1
    r0 = results[0]
    qr = "QR ok" if r0.qr_hash_ok else ("QR MISMATCH" if r0.qr else "no QR")
    print(f"Sheet found: {r0.n_markers}/4 markers, {qr}, {r0.px_per_mm_photo:.1f} px/mm, "
          f"gap-margin {r0.gap_dL:+.2f} L*. Measured {len(results)} block(s):")
    for r in results:
        Ls = [p["L"] for p in r.patches if p["L"] == p["L"]]
        rng = f"L* {min(Ls):.1f}..{max(Ls):.1f}" if Ls else "no patches"
        print(f"  #{r.index:<3} {_settings_str(r.settings):<24} {rng}")
    for w in dict.fromkeys(w for r in results for w in r.warnings):  # sheet-wide: print each once
        print(f"WARNING: {w}")
    print("Wrote " + "\n      ".join([paths["patches"], paths["levels"], paths["summary"]]
                                   + ([paths["debug"]] if "debug" in paths else [])))
    return 0


def cmd_fit(a: argparse.Namespace) -> int:
    import csv

    from .fit import fit_curve, fit_ladder, read_measure_summary, read_measurements
    from .plots import plot_family, plot_fit
    from .profile import profile_from_fit, save_profile

    meas = read_measurements(Path(a.meas))
    if not meas:
        print(f"No measurements in {a.meas}")
        return 1
    summary = read_measure_summary(Path(a.meas)) or {}
    wanted = [int(x) for x in a.coupons.split(",")] if a.coupons else sorted(meas)
    out = Path(a.out)
    stem = out.with_suffix("")
    multi = len(wanted) > 1

    base_md = {
        "material": a.material, "machine": a.machine, "software": a.software, "focus": a.focus,
        "passes": a.passes, "capture": a.capture, "notes": a.notes,
        "layout_hash": summary.get("layout_hash"), "source": {"measurements": str(a.meas), "image": summary.get("image")},
    }
    fits, rows = [], []
    for k in wanted:
        if k not in meas:
            print(f"  coupon #{k}: not in {a.meas}, skipped")
            continue
        d = meas[k]
        settings = dict(d["settings"])
        for key, val in (("speed_mm_s", a.speed), ("power_pct", a.power), ("lines_per_cm", a.lines_per_cm)):
            if settings.get(key) is None and val is not None:
                settings[key] = val
        fit = fit_curve(d["g"], d["L"], settings, k, tol=a.tol, clip_dark=a.clip_dark, clip_light=a.clip_light)
        fits.append(fit)
        path = Path(f"{stem}_c{k}.json") if multi else stem.with_suffix(".json")
        prof = profile_from_fit(fit, {**base_md, "coupon": k}, ladder=fit_ladder(d.get("ladder", [])))
        save_profile(prof, path)
        if not a.no_plot:
            plot_fit(fit, path.with_suffix(".png"))
        rows.append({
            "coupon": k, **{kk: settings.get(kk) for kk in ("speed_mm_s", "power_pct", "lines_per_cm")},
            "direction": "darkens" if fit.direction > 0 else "lightens",
            "L_min": round(fit.L_min, 2), "L_max": round(fit.L_max, 2), "dL": round(fit.dL, 2),
            "g_min": round(fit.g_lo, 1), "g_max": round(fit.g_hi, 1),
            "tones": round(fit.tones(), 1), "repeat_sd_L": round(fit.sigma, 3), "rmse_L": round(fit.rmse, 3),
            "profile": str(path),
        })
        print(f"  #{k:<3} {_settings_str(settings):<24} {fit.tones():4.0f} tones  usable ΔL* {fit.dL:5.1f}  "
              f"(L* {fit.L_min:5.1f}..{fit.L_max:5.1f}, g {fit.g_lo:3.0f}..{fit.g_hi:3.0f})  -> {path}")
        lad = prof.get("dither_ladder")
        if lad:
            print(f"       light gap bridged: gray-{lad['dot_gray']:g} dots on bare material cover "
                  f"L* {min(lad['L']):.1f}..{max(lad['L']):.1f} ({len(lad['coverage'])} ladder steps)")
        for w in prof["warnings"]:
            print(f"       WARNING: {w}")
    if not fits:
        return 1
    if multi:
        sp = Path(f"{stem}_summary.csv")
        with open(sp, "w", newline="") as f:
            wr = csv.DictWriter(f, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"Wrote {sp}")
        if not a.no_plot:
            fp = Path(f"{stem}_family.png")
            plot_family(fits, fp, title=f"Tone curves by speed{': ' + a.material if a.material else ''}")
            print(f"Wrote {fp}")
    return 0


def cmd_apply(a: argparse.Namespace) -> int:
    from .apply import ToneOptions, run

    if a.width_mm is None and a.height_mm is None:
        print("Give the engraved size: --width-mm and/or --height-mm")
        return 2
    tone = ToneOptions(black=a.black, white=a.white, gamma=a.gamma, auto_levels=a.auto_levels)
    res, prof = run(
        Path(a.image), Path(a.profile), Path(a.out), preview=Path(a.preview) if a.preview else None,
        width_mm=a.width_mm, height_mm=a.height_mm, px_per_mm=a.px_per_mm, tone=tone,
        dither=a.dither == "tpdf", seed=a.seed, ladder=not a.no_ladder,
    )
    md = prof["metadata"]
    ur = prof["usable_range"]
    h, w = res.gray.shape
    print(f"Wrote {a.out}  ({w} x {h} px, {res.px_per_mm:g} px/mm = {25.4 * res.px_per_mm:.0f} DPI)")
    if a.preview:
        print(f"      {a.preview}")
    if res.dotted is not None:
        lad, gp = prof["dither_ladder"], prof["light_gap"]
        print(f"Tones mapped into L* {ur['L_min']:.1f}..{max(lad['L']):.1f}: power (gray {ur['g_min']:.0f}..{ur['g_max']:.0f}) "
              f"up to L* {gp['L_floor']:.1f}, then gray-{lad['dot_gray']:g} dots on bare material "
              f"({100 * res.dotted.mean():.0f}% of the image is dotted).")
        print("The dots only work at one pixel per scan line: don't scale or resample the image in XCS.")
    else:
        print(f"Tones mapped into L* {ur['L_min']:.1f}..{ur['L_max']:.1f} (gray {ur['g_min']:.0f}..{ur['g_max']:.0f}).")
    if prof.get("light_gap") and res.dotted is None:
        gp = prof["light_gap"]
        print(f"Light gap: this setting jumps from L* {gp['L_floor']:.0f} straight to bare material, so pure white "
              "stays bare and everything else burns at least that dark. Raise --white to choose how pale an input "
              "counts as white.")
    print("In XCS:")
    print(f"  size      {res.width_mm:.2f} x {res.height_mm:.2f} mm  (type it in; don't rely on DPI)")
    print("  mode      Grayscale; brightness/contrast/sharpness at neutral (as during calibration)")
    print(f"  settings  {_settings_str(md)}"
          + (f", {md['passes']} pass(es)" if md.get("passes") else "")
          + (f"  [material: {md['material']}]" if md.get("material") else ""))
    lpc = md.get("lines_per_cm")
    if lpc and abs(res.px_per_mm - lpc / 10) > 1e-6:
        print(f"  NOTE: image is {res.px_per_mm:g} px/mm but the profile used {lpc:g} lines/cm "
              f"({lpc / 10:g} px/mm); XCS will resample."
              + (" That breaks up the light-gap dots: leave --px-per-mm at its default." if res.dotted is not None else ""))
    return 0


def cmd_verify_make(a: argparse.Namespace) -> int:
    from .profile import load_profile
    from .verify import make_verify_target

    prof = load_profile(Path(a.profile))
    layout = make_verify_target(prof, Path(a.out), steps=a.steps, repeats=a.repeats, index=a.index, seed=a.seed,
                                px_per_mm=a.px_per_mm, patch_mm=a.patch_mm, gap_mm=a.gap_mm,
                                profile_path=str(a.profile))
    p = layout["_paths"]
    cw, ch = layout["sheet_size_mm"]
    print(f"Wrote {p['svg']}\n      {p['png']}\n      {p['layout']}")
    print(f"Verification wedge: {a.steps} steps x {a.repeats}, coupon #{a.index}, {cw:g} x {ch:g} mm.")
    print(f"Engrave it with the profile's settings: Grayscale, {_settings_str(prof['metadata'])}, neutral adjustments.")
    print("Engrave the fiducials (markers/QR/label) as a dark vector fill. Then run 'lasercal verify check'.")
    return 0


def cmd_verify_check(a: argparse.Namespace) -> int:
    import json

    from .measure import load_image, measure_image, write_debug
    from .plots import plot_verify
    from .target import load_layout
    from .verify import analyse_wedge

    layout = load_layout(Path(a.layout))
    if "verify" not in layout:
        print(f"{a.layout} is not a verification layout (make one with 'lasercal verify make')")
        return 2
    img = load_image(Path(a.image))
    results, markers = measure_image(img, layout)
    if not results:
        print("Verification coupon not found in the image.")
        return 1
    res = results[0]
    for w in res.warnings:
        print(f"WARNING: {w}")
    if a.debug:
        write_debug(Path(a.debug), img, layout, results, markers)
    rep = analyse_wedge(res.patches, layout, a.jnd)
    out = Path(a.out)
    plot_verify(rep, out)
    out.with_suffix(".json").write_text(json.dumps(
        {"summary": rep.summary(), "steps": [
            {"t": float(t), "g": float(g), "L_target": float(lt), "L_mean": float(lm), "L_sd": float(sd), "n": int(n)}
            for t, g, lt, lm, sd, n in zip(rep.t, rep.g, rep.L_target, rep.L_mean, rep.L_sd, rep.n)]}, indent=1))

    print(f"{'PASS' if rep.passed else 'FAIL'}: max |dev| {rep.max_abs:.2f} L* (tolerance {rep.tol:.1f}), "
          f"RMS {rep.rms:.2f}, R² {rep.r2:.4f}, slope {rep.slope:.3f}, offset {rep.bias:+.2f}")
    for d in rep.diagnosis:
        print(f"  -> {d}")
    print(f"Wrote {out}\n      {out.with_suffix('.json')}")
    return 0


def _settings_str(s: dict) -> str:
    parts = []
    if s.get("speed_mm_s") is not None:
        parts.append(f"{s['speed_mm_s']:g} mm/s")
    if s.get("power_pct") is not None:
        parts.append(f"{s['power_pct']:g}%")
    if s.get("lines_per_cm") is not None:
        parts.append(f"{s['lines_per_cm']:g} L/cm")
    return " ".join(parts) or "(settings unknown)"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="lasercal", description=__doc__)
    ap.add_argument("--version", action="version", version=f"lasercal {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("target", help="generate a calibration coupon sheet (SVG + PNG + layout JSON)")
    t.add_argument("--out", default="target.svg", help="output path; .svg/.png/.layout.json are written")
    t.add_argument("--levels", type=int, default=20, help="number of gray levels (spanning 0..255 by default)")
    t.add_argument("--gray-range", help="LO,HI: spread the levels over this gray range only, e.g. 230,255")
    t.add_argument("--values", help="explicit comma list of grays to use as the levels (overrides --levels)")
    t.add_argument("--dither-dots", help="dither test sheet: comma list of dot grays to mix with bare pixels, e.g. 240,0")
    t.add_argument("--dither-ladder", type=float, metavar="GRAY",
                   help="calibration sheet: add a ladder of GRAY dots mixed with bare pixels to every block, "
                        "for bridging the light gap (e.g. 240)")
    t.add_argument("--dither-coverages",
                   help="dot coverages in %% (0 and 100 are always included) [dither test sheet: "
                        "5,10,20,35,50,65,80,90,95; ladder: 5,10,15,20,30,40,50,65]")
    t.add_argument("--repeats", type=int, default=1, help="copies of each level per block")
    t.add_argument("--patch-mm", type=float, default=4.0)
    t.add_argument("--gap-mm", type=float, default=1.5)
    t.add_argument("--marker-mm", type=float, default=7.0)
    t.add_argument("--quiet-mm", type=float, default=2.0, help="white margin around markers and grid")
    t.add_argument("--px-per-mm", type=float, default=10.0, help="bitmap resolution (10 px/mm = 254 DPI)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--first-coupon", type=int, default=0,
                   help="number blocks from N (sheet marker IDs 4N..4N+3); sheets with different numbers can share a photo")
    t.add_argument("--speeds", help="comma list of speeds (mm/s): one block column per speed")
    t.add_argument("--powers", help="comma list of powers (%%): one block row per power")
    t.add_argument("--lines-per-cm", help="comma list of lines/cm: one block row per value (per power)")
    t.add_argument("--no-qr", action="store_true", help="omit the QR code")
    t.add_argument("--no-label", action="store_true", help="omit the engraved block numbers")
    t.set_defaults(func=cmd_target)

    s = sub.add_parser(
        "simulate",
        help="fake an engraved + photographed coupon sheet (with ground truth) to test the pipeline",
    )
    s.add_argument("--layout", required=True, help="the .layout.json written by 'lasercal target'")
    s.add_argument("--out", default="fake_photo.jpg", help="output image (.jpg or .png)")
    s.add_argument("--material", default="basswood", help="basswood | plywood | slate")
    s.add_argument("--capture", default="phone", help="phone | phone-hdr | scan")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--threshold-pct", type=float, help="tube firing threshold, %% power")
    s.add_argument("--xcs-min-power-pct", type=float, help="power XCS commands for white pixels")
    s.add_argument("--xcs-floor-pct", type=float, help="minimum power for every gray below the white cutoff")
    s.add_argument("--xcs-white-cutoff", type=float, help="grays at or above this don't fire (e.g. 251)")
    s.add_argument("--e0", type=float, help="burn energy scale E0, J/mm^2")
    s.add_argument("--k", type=float, help="burn response steepness")
    s.add_argument("--beta", type=float, help="speed-efficiency exponent (0 = pure energy law)")
    s.add_argument("--tau-ms", type=float, help="tube response time, ms")
    s.set_defaults(func=cmd_simulate)

    m = sub.add_parser("measure", help="measure patch lightness from a photo/scan of an engraved sheet")
    m.add_argument("--image", required=True, help="photo or scan (JPEG/PNG/TIFF, 8 or 16 bit)")
    m.add_argument("--layout", required=True, help="the .layout.json written by 'lasercal target'")
    m.add_argument("--out", default="meas.csv", help="per-patch CSV; also writes <stem>_levels.csv and <stem>.json")
    m.add_argument("--debug", help="write an overlay image here (detected markers and sample boxes)")
    m.add_argument("--coupons", help="comma list of coupon indices to measure (default: all found)")
    m.add_argument("--rect-px-per-mm", type=float, default=20.0, help="rectification resolution")
    m.add_argument("--sample-frac", type=float, default=0.45, help="central fraction of each patch to sample")
    m.add_argument("--flat-degree", type=int, default=2, help="polynomial degree of the lighting model")
    m.set_defaults(func=cmd_measure)

    f = sub.add_parser("fit", help="fit tone curves and write profiles (+ plots) from measurements")
    f.add_argument("--meas", required=True, help="per-patch CSV from 'lasercal measure'")
    f.add_argument("--out", default="profile.json",
                   help="profile path; with several coupons writes <stem>_c<k>.json, _summary.csv, _family.png")
    f.add_argument("--coupons", help="comma list of coupon indices (default: all)")
    f.add_argument("--clip-dark", type=float, help="don't target anything darker than this L* (e.g. glossy char)")
    f.add_argument("--clip-light", type=float, help="don't target anything lighter than this L*")
    f.add_argument("--tol", type=float, help="plateau tolerance in L* (default: from repeat noise)")
    f.add_argument("--no-plot", action="store_true")
    g = f.add_argument_group("metadata recorded in the profile")
    g.add_argument("--material", help='e.g. "3 mm basswood ply, batch 2026-11"')
    g.add_argument("--machine", help="default: xTool P2 (original), 55 W CO2")
    g.add_argument("--software", help="e.g. 'xTool Creative Space 2.6'")
    g.add_argument("--focus", help="e.g. 'auto, 0 mm offset'")
    g.add_argument("--passes", type=int)
    g.add_argument("--capture", help="'flatbed scan' or 'phone'")
    g.add_argument("--notes")
    g.add_argument("--speed", type=float, help="speed (mm/s) for coupons with none recorded")
    g.add_argument("--power", type=float, help="power (%%) for coupons with none recorded")
    g.add_argument("--lines-per-cm", type=float, help="lines/cm for coupons with none recorded")
    f.set_defaults(func=cmd_fit)

    p = sub.add_parser("apply", help="pre-correct an image with a profile, ready for XCS grayscale mode")
    p.add_argument("--image", required=True, help="any image (color is converted via CIE L*)")
    p.add_argument("--profile", required=True, help="profile JSON from 'lasercal fit'")
    p.add_argument("--out", default="engrave.png")
    p.add_argument("--width-mm", type=float, help="engraved width (height follows the aspect ratio)")
    p.add_argument("--height-mm", type=float, help="engraved height")
    p.add_argument("--px-per-mm", type=float, help="output resolution (default: profile lines/cm / 10)")
    p.add_argument("--black", type=float, default=0.0, help="input L* mapped to the darkest tone")
    p.add_argument("--white", type=float, default=100.0, help="input L* mapped to the lightest tone")
    p.add_argument("--gamma", type=float, default=1.0, help=">1 darkens midtones, <1 lightens")
    p.add_argument("--auto-levels", action="store_true", help="stretch the 0.5..99.5 percentile to full range")
    p.add_argument("--dither", choices=["tpdf", "none"], default="tpdf")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-ladder", action="store_true",
                   help="ignore the profile's dither ladder (light-gap tones then burn at the curve's light end)")
    p.add_argument("--preview", help="write a before/after prediction image here")
    p.set_defaults(func=cmd_apply)

    v = sub.add_parser("verify", help="check a profile on real material with a corrected step wedge")
    vs = v.add_subparsers(dest="verify_cmd", required=True)
    vm = vs.add_parser("make", help="make a verification coupon (SVG/PNG/layout) from a profile")
    vm.add_argument("--profile", required=True)
    vm.add_argument("--out", default="verify.svg")
    vm.add_argument("--steps", type=int, default=16, help="number of evenly spaced desired tones")
    vm.add_argument("--repeats", type=int, default=2)
    vm.add_argument("--index", type=int, default=60, help="coupon index (marker IDs 4*index..4*index+3)")
    vm.add_argument("--patch-mm", type=float, default=4.0)
    vm.add_argument("--gap-mm", type=float, default=1.5)
    vm.add_argument("--px-per-mm", type=float, help="default: profile lines/cm / 10")
    vm.add_argument("--seed", type=int, default=0)
    vm.set_defaults(func=cmd_verify_make)
    vc = vs.add_parser("check", help="measure an engraved verification coupon and report linearity")
    vc.add_argument("--image", required=True)
    vc.add_argument("--layout", required=True, help="the .layout.json written by 'verify make'")
    vc.add_argument("--out", default="verify_report.png", help="report plot; a .json summary is written beside it")
    vc.add_argument("--debug", help="measurement overlay image")
    vc.add_argument("--jnd", type=float, default=2.3, help="smallest visible L* step (tolerance floor)")
    vc.set_defaults(func=cmd_verify_check)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as e:  # bad input: say so plainly, no traceback
        print(f"lasercal {args.cmd}: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
