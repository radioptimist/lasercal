"""Command-line interface: ``lasercal <subcommand> ...``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.replace(" ", "").split(",") if x]


def cmd_target(a: argparse.Namespace) -> int:
    from .target import TargetSpec, coupon_label, write_target

    spec = TargetSpec(
        levels=a.levels,
        repeats=a.repeats,
        patch_mm=a.patch_mm,
        gap_mm=a.gap_mm,
        marker_mm=a.marker_mm,
        quiet_mm=a.quiet_mm,
        qr=not a.no_qr,
        label=not a.no_label,
        seed=a.seed,
        px_per_mm=a.px_per_mm,
        speeds_mm_s=_floats(a.speeds) if a.speeds else [None],
        powers_pct=_floats(a.powers) if a.powers else [None],
        lines_per_cm=a.lines_per_cm,
    )
    layout = write_target(spec, Path(a.out))
    sw, sh = layout["sheet_size_mm"]
    cw, ch = layout["coupon"]["size_mm"]
    p = layout["_paths"]
    n = len(layout["coupons"])
    print(f"Wrote {p['svg']}\n      {p['png']}\n      {p['layout']}")
    print(f"Layout {layout['layout_hash']}: {n} coupon(s), {spec.levels} levels x {spec.repeats} repeats")
    print(f"Sheet size: {sw:g} x {sh:g} mm   (each coupon {cw:g} x {ch:g} mm)")
    print("In XCS: set the sheet's size to exactly this (or scale it uniformly and note the factor).")
    if n > 1 or layout["coupons"][0]["settings"]["speed_mm_s"] is not None:
        print("Assign each coupon's patch image these Grayscale settings:")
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
            f"  #{c['index']:<3} {c['speed_mm_s']:g} mm/s {c['power_pct']:g}%:  "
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
        manual=a.manual,
    )
    print(f"Detected {len(markers)} marker(s); measured {len(results)} coupon(s).")
    for r in results:
        s = r.settings
        how = "manual" if r.manual else f"{r.n_markers}/4 markers, reproj {r.reproj_rms_px:.2f} px"
        qr = "QR ok" if r.qr_hash_ok else ("QR MISMATCH" if r.qr else "no QR")
        Ls = [p["L"] for p in r.patches if p["L"] == p["L"]]
        rng = f"L* {min(Ls):.1f}..{max(Ls):.1f}" if Ls else "no patches"
        spd = f"{s['speed_mm_s']:g} mm/s" if s.get("speed_mm_s") is not None else "speed ?"
        pwr = f"{s['power_pct']:g}%" if s.get("power_pct") is not None else "power ?"
        print(f"  #{r.index:<3} {spd:>10} {pwr:>5}  {how}, {qr}, {rng}, "
              f"{r.px_per_mm_photo:.1f} px/mm, gap-margin {r.gap_dL:+.2f} L*")
        for w in r.warnings:
            print(f"       WARNING: {w}")
    if not results:
        print("No coupons found. Check the layout file, or rerun with --manual to click the markers.")
        return 1
    print("Wrote " + "\n      ".join([paths["patches"], paths["levels"], paths["summary"]] + paths.get("debug", [])))
    return 0


def cmd_fit(a: argparse.Namespace) -> int:
    import csv

    from .fit import fit_curve, read_measure_summary, read_measurements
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
        save_profile(profile_from_fit(fit, {**base_md, "coupon": k}), path)
        if not a.no_plot:
            plot_fit(fit, path.with_suffix(".png"))
        p = fit.parametric or {}
        rows.append({
            "coupon": k, **{kk: settings.get(kk) for kk in ("speed_mm_s", "power_pct", "lines_per_cm")},
            "direction": "darkens" if fit.direction > 0 else "lightens",
            "L_min": round(fit.L_min, 2), "L_max": round(fit.L_max, 2), "dL": round(fit.dL, 2),
            "g_min": round(fit.g_lo, 1), "g_max": round(fit.g_hi, 1),
            "repeat_sd_L": round(fit.sigma, 3), "rmse_L": round(fit.rmse, 3),
            "g_threshold": round(p["g_threshold"], 1) if p else None,
            "u0": round(p["u0"], 4) if p else None, "k": round(p["k"], 3) if p else None,
            "profile": str(path),
        })
        print(f"  #{k:<3} {_settings_str(settings):<28} usable ΔL* {fit.dL:5.1f}  "
              f"(L* {fit.L_min:5.1f}..{fit.L_max:5.1f}, g {fit.g_lo:3.0f}..{fit.g_hi:3.0f})  -> {path}")
        for w in fit.warnings:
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
            plot_family(fits, fp, title=f"Tone curves by speed and power{': ' + a.material if a.material else ''}")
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
        dither=a.dither == "tpdf", seed=a.seed,
    )
    md = prof["metadata"]
    ur = prof["usable_range"]
    h, w = res.gray.shape
    print(f"Wrote {a.out}  ({w} x {h} px, {res.px_per_mm:g} px/mm = {25.4 * res.px_per_mm:.0f} DPI)")
    if a.preview:
        print(f"      {a.preview}")
    print(f"Tones mapped into L* {ur['L_min']:.1f}..{ur['L_max']:.1f} (gray {ur['g_min']:.0f}..{ur['g_max']:.0f}).")
    print("In XCS:")
    print(f"  size      {res.width_mm:.2f} x {res.height_mm:.2f} mm  (type it in; don't rely on DPI)")
    print(f"  mode      Grayscale; brightness/contrast/sharpness at neutral (as during calibration)")
    print(f"  settings  {_settings_str(md)}"
          + (f", {md['passes']} pass(es)" if md.get("passes") else "")
          + (f"  [material: {md['material']}]" if md.get("material") else ""))
    lpc = md.get("lines_per_cm")
    if lpc and abs(res.px_per_mm - lpc / 10) > 1e-6:
        print(f"  NOTE: image is {res.px_per_mm:g} px/mm but the profile used {lpc:g} lines/cm "
              f"({lpc / 10:g} px/mm); XCS will resample.")
    return 0


def cmd_tradeoff(a: argparse.Namespace) -> int:
    from .plots import plot_tradeoff
    from .tradeoff import JobModel, analyse, load_profiles, write_csv

    job = JobModel(a.job_width_mm, a.job_height_mm, a.overscan_mm, a.accel)
    t = analyse(load_profiles(a.profiles), job, a.jnd)
    rec = t.recommend(a.min_fraction)
    out = Path(a.out)
    csv_path = out.with_suffix(".csv")
    write_csv(t, csv_path)
    plot_tradeoff(t, out, title=f"Tonal range vs engrave time{': ' + a.title if a.title else ''}", recommend=rec)

    print(f"Reference job {job.width_mm:g} x {job.height_mm:g} mm. Tones use step = max({a.jnd:g} L*, 2σ).")
    print(f"  {'setting':<20} {'ΔL*':>6} {'σ':>5} {'tones':>6} {'time':>8}  pareto")
    for s in sorted(t.settings, key=lambda s: s.seconds):
        print(f"  {s.label:<20} {s.dL:6.1f} {s.sigma:5.2f} {s.tones:6.1f} {s.seconds / 60:7.1f}m  "
              f"{'*' if s.pareto else ''}")
    best = max(t.settings, key=lambda s: s.tones)
    print(f"Most tones: {best.label} ({best.tones:.0f} tones, {best.seconds / 60:.1f} min).")
    print(f"Suggested:  {rec.label} ({rec.tones:.0f} tones = {100 * rec.tones / best.tones:.0f}% of best, "
          f"{rec.seconds / 60:.1f} min = {best.seconds / rec.seconds:.1f}x faster)  -> {rec.path}")
    if t.beta is not None:
        se = f" ± {t.beta_se:.3f}" if t.beta_se is not None else ""
        print(f"Energy law: X0 ∝ v^-β with β = {t.beta:.3f}{se} "
              "(0 = burn depends only on energy density; > 0 = slow passes lose heat).")
    for n in t.notes:
        print(f"Note: {n}")
    print(f"Wrote {out}\n      {csv_path}")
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
    from .profile import save_profile
    from .target import load_layout
    from .verify import analyse_wedge, refine_profile

    layout = load_layout(Path(a.layout))
    if "verify" not in layout:
        print(f"{a.layout} is not a verification layout (make one with 'lasercal verify make')")
        return 2
    img = load_image(Path(a.image))
    results, markers = measure_image(img, layout, keep_debug=a.debug is not None)
    if not results:
        print("Verification coupon not found in the image.")
        return 1
    res = results[0]
    for w in res.warnings:
        print(f"WARNING: {w}")
    if a.debug:
        write_debug(Path(a.debug), img, layout, results, markers, 20.0, 0.55)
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
    if a.refine:
        new = refine_profile(layout["verify"]["profile"], rep, note=f"from {a.image}")
        save_profile(new, Path(a.refine))
        ur = new["usable_range"]
        print(f"Refined profile -> {a.refine}  (usable L* {ur['L_min']:.1f}..{ur['L_max']:.1f}). "
              "Verify it with a fresh 'verify make' + 'verify check'.")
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
    t.add_argument("--levels", type=int, default=32, help="number of gray levels spanning 0..255")
    t.add_argument("--repeats", type=int, default=2, help="copies of each level per coupon")
    t.add_argument("--patch-mm", type=float, default=8.0)
    t.add_argument("--gap-mm", type=float, default=3.0)
    t.add_argument("--marker-mm", type=float, default=10.0)
    t.add_argument("--quiet-mm", type=float, default=3.0, help="white margin around markers and grid")
    t.add_argument("--px-per-mm", type=float, default=10.0, help="bitmap resolution (10 px/mm = 254 DPI)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--speeds", help="comma list of speeds (mm/s): one coupon column per speed")
    t.add_argument("--powers", help="comma list of powers (%%): one coupon row per power")
    t.add_argument("--lines-per-cm", type=float, help="the lines/cm you will use in XCS (recorded)")
    t.add_argument("--no-qr", action="store_true", help="omit the QR code")
    t.add_argument("--no-label", action="store_true", help="omit the settings label")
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
    s.add_argument("--e0", type=float, help="burn energy scale E0, J/mm^2")
    s.add_argument("--k", type=float, help="burn response steepness")
    s.add_argument("--beta", type=float, help="speed-efficiency exponent (0 = pure energy law)")
    s.add_argument("--tau-ms", type=float, help="tube response time, ms")
    s.set_defaults(func=cmd_simulate)

    m = sub.add_parser("measure", help="measure patch lightness from a photo/scan of an engraved sheet")
    m.add_argument("--image", required=True, help="photo or scan (JPEG/PNG/TIFF, 8 or 16 bit)")
    m.add_argument("--layout", required=True, help="the .layout.json written by 'lasercal target'")
    m.add_argument("--out", default="meas.csv", help="per-patch CSV; also writes <stem>_levels.csv and <stem>.json")
    m.add_argument("--debug", help="write overlay images here (overview + one panel per coupon)")
    m.add_argument("--coupons", help="comma list of coupon indices to measure (default: all found)")
    m.add_argument("--manual", action="store_true", help="click marker centres for coupons not auto-detected")
    m.add_argument("--rect-px-per-mm", type=float, default=20.0, help="rectification resolution")
    m.add_argument("--sample-frac", type=float, default=0.55, help="central fraction of each patch to sample")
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
    p.add_argument("--preview", help="write a before/after prediction image here")
    p.set_defaults(func=cmd_apply)

    o = sub.add_parser("tradeoff", help="compare a speed x power sweep: tonal range vs engrave time")
    o.add_argument("--profiles", nargs="+", required=True, help="profile JSONs from 'lasercal fit' (one per setting)")
    o.add_argument("--out", default="tradeoff.png", help="plot; a .csv with the same stem is also written")
    o.add_argument("--job-width-mm", type=float, default=100.0, help="reference job width for time estimates")
    o.add_argument("--job-height-mm", type=float, default=100.0, help="reference job height")
    o.add_argument("--overscan-mm", type=float, default=2.0, help="extra travel per line end")
    o.add_argument("--accel", type=float, help="head acceleration mm/s^2 (replaces --overscan-mm)")
    o.add_argument("--jnd", type=float, default=2.3, help="smallest visible L* step")
    o.add_argument("--min-fraction", type=float, default=0.9,
                   help="suggest the fastest setting with at least this fraction of the best tone count")
    o.add_argument("--title", help="e.g. the material name")
    o.set_defaults(func=cmd_tradeoff)

    v = sub.add_parser("verify", help="check a profile on real material with a corrected step wedge")
    vs = v.add_subparsers(dest="verify_cmd", required=True)
    vm = vs.add_parser("make", help="make a verification coupon (SVG/PNG/layout) from a profile")
    vm.add_argument("--profile", required=True)
    vm.add_argument("--out", default="verify.svg")
    vm.add_argument("--steps", type=int, default=16, help="number of evenly spaced desired tones")
    vm.add_argument("--repeats", type=int, default=2)
    vm.add_argument("--index", type=int, default=60, help="coupon index (marker IDs 4*index..4*index+3)")
    vm.add_argument("--patch-mm", type=float, default=8.0)
    vm.add_argument("--gap-mm", type=float, default=3.0)
    vm.add_argument("--px-per-mm", type=float, help="default: profile lines/cm / 10")
    vm.add_argument("--seed", type=int, default=0)
    vm.set_defaults(func=cmd_verify_make)
    vc = vs.add_parser("check", help="measure an engraved verification coupon and report linearity")
    vc.add_argument("--image", required=True)
    vc.add_argument("--layout", required=True, help="the .layout.json written by 'verify make'")
    vc.add_argument("--out", default="verify_report.png", help="report plot; a .json summary is written beside it")
    vc.add_argument("--refine", help="also write a refined profile here")
    vc.add_argument("--debug", help="measurement overlay images")
    vc.add_argument("--jnd", type=float, default=2.3, help="smallest visible L* step (tolerance floor)")
    vc.set_defaults(func=cmd_verify_check)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
