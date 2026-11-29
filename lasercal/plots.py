"""Diagnostic plots (matplotlib, headless)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .fit import CurveFit  # noqa: E402

# Reference palette (light surface): see the dataviz guidance.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
ZONE = "#efeee9"
# Ordinal blue ramp (light -> dark), surface-safe from step 250.
BLUE_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def settings_text(s: dict) -> str:
    parts = []
    if s.get("speed_mm_s") is not None:
        parts.append(f"{s['speed_mm_s']:g} mm/s")
    if s.get("power_pct") is not None:
        parts.append(f"{s['power_pct']:g}% power")
    if s.get("lines_per_cm") is not None:
        parts.append(f"{s['lines_per_cm']:g} lines/cm")
    return ", ".join(parts) or "settings not recorded"


def plot_fit(fit: CurveFit, path: Path, title: str | None = None) -> None:
    """Two panels: measured response with fit and zones; the correction LUT."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [1.45, 1]})
    for ax in (a1, a2):
        _style(ax)

    g = np.linspace(0, 255, 1021)
    lo = min(fit.patch_L.min(), fit.forward(g).min())
    hi = max(fit.patch_L.max(), fit.forward(g).max())
    pad = 0.06 * (hi - lo + 1)

    for zone, name in ((fit.saturation, "saturated"), (fit.dead_zone, "tube not firing")):
        if zone:
            a1.axvspan(zone[0], zone[1], color=ZONE, lw=0, zorder=0)
            a1.text((zone[0] + zone[1]) / 2, hi + pad * 0.6, name, ha="center", va="center",
                    color=INK_2, fontsize=9)
    a1.scatter(fit.patch_g, fit.patch_L, s=14, color=MUTED, alpha=0.75, lw=0, label="patches", zorder=2)
    a1.step(fit.levels, fit.iso, where="mid", color=INK_2, lw=1, alpha=0.6, label="isotonic fit", zorder=3)
    if fit.parametric:
        p = fit.parametric
        from .fit import parametric_model

        a1.plot(g, parametric_model(g, p["Yw"], p["B"], p["u_th"], p["u0"], p["k"]), color=ORANGE, lw=1.5,
                ls=(0, (4, 3)), label=f"physics model (rmse {p['rmse']:.2f})", zorder=4)
    a1.plot(g, fit.forward(g), color=BLUE, lw=2, label=f"smooth fit (rmse {fit.rmse:.2f})", zorder=5)
    a1.scatter(fit.knots_g, fit.knots_L, s=40, color=BLUE, edgecolor=SURFACE, lw=1.5, zorder=6)

    a1.set_xlim(-3, 258)
    a1.set_ylim(lo - pad, hi + pad * 1.4)
    a1.set_xlabel("XCS input gray g  (0 = full power)")
    a1.set_ylabel("measured lightness L*  (bare material = 100)")
    a1.set_title("Material response", loc="left", color=INK, fontsize=11)
    a1.legend(loc="lower right" if fit.direction > 0 else "lower left", frameon=False, fontsize=9,
              labelcolor=INK_2)
    t =np.arange(256) / 255 * 100
    a2.plot(t, np.arange(256), color=AXIS, lw=1, ls=(0, (2, 2)), label="no correction")
    a2.plot(t, fit.lut, color=BLUE, lw=2, label="corrected")
    a2.set_xlim(0, 100)
    a2.set_ylim(-3, 258)
    a2.set_xlabel("desired lightness  (% of usable range)")
    a2.set_ylabel("gray to send to XCS")
    a2.set_title("Correction LUT", loc="left", color=INK, fontsize=11)
    a2.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK_2)

    head = title or (f"Coupon #{fit.coupon}: " if fit.coupon is not None else "") + settings_text(fit.settings)
    fig.suptitle(head, x=0.01, y=0.985, ha="left", color=INK, fontsize=13, fontweight="bold")
    clip = (" (clipped)" if fit.clipped else "")
    fig.text(0.01, 0.915,
             f"Usable range ΔL* {fit.dL:.1f}{clip}: L* {fit.L_min:.1f} to {fit.L_max:.1f}, "
             f"from gray {fit.g_lo:.0f} to {fit.g_hi:.0f}.   Repeat noise σ = {fit.sigma:.2f} L*.",
             ha="left", color=INK_2, fontsize=10)
    if fit.warnings:
        fig.text(0.01, 0.005, "⚠ " + " | ".join(fit.warnings), fontsize=8, color=INK_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_family(fits: list[CurveFit], path: Path, title: str = "Tone curves by speed and power") -> None:
    """Small multiples: one panel per power, one curve per speed (ordinal blue ramp)."""
    powers = sorted({f.settings.get("power_pct") for f in fits}, key=lambda v: (v is None, v))
    speeds = sorted({f.settings.get("speed_mm_s") for f in fits}, key=lambda v: (v is None, v))
    n = len(powers)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n + 1, 4.8), facecolor=SURFACE, sharey=True, squeeze=False)
    ramp = (BLUE_RAMP[:: max(1, len(BLUE_RAMP) // max(len(speeds), 1))] + BLUE_RAMP)[: len(speeds)]
    # Darkest = slowest (most energy).
    color = {sp: ramp[len(speeds) - 1 - i] for i, sp in enumerate(speeds)}
    g = np.linspace(0, 255, 1021)
    for ax, pw in zip(axes[0], powers):
        _style(ax)
        sub = [f for f in fits if f.settings.get("power_pct") == pw]
        for f in sorted(sub, key=lambda f: (f.settings.get("speed_mm_s") is None, f.settings.get("speed_mm_s"))):
            sp = f.settings.get("speed_mm_s")
            lab = f"{sp:g} mm/s" if sp is not None else f"#{f.coupon}"
            ax.plot(g, f.forward(g), color=color[sp], lw=2, label=f"{lab}  (ΔL* {f.dL:.0f})")
            ax.scatter(f.levels, f.L_mean, s=10, color=color[sp], lw=0, alpha=0.8)
        ax.set_title(f"{pw:g}% power" if pw is not None else "power not recorded", loc="left", color=INK,
                     fontsize=11)
        ax.set_xlabel("XCS input gray g")
        ax.set_xlim(-3, 258)
        ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK_2, title="speed",
                  title_fontsize=9)
    axes[0][0].set_ylabel("lightness L*  (bare = 100)")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_apply_preview(res, profile: dict, path: Path) -> None:
    """Input image vs predicted engraving without and with correction, plus the tone response.

    Predictions use the profile's measured forward curve. "Without correction"
    means sending the image's own sRGB gray codes straight to XCS.
    """
    from . import color
    from .apply import predict_L

    fc_L = np.asarray(profile["forward_curve"]["L"], float)
    ref = max(100.0, float(fc_L.max()))

    def show(L):
        return color.lstar_to_gray8(np.clip(L, 0, None) * 100.0 / ref) / 255.0

    step = max(1, int(np.ceil(max(res.L_in.shape) / 700)))
    L_in = res.L_in[::step, ::step]
    naive_g = np.round(color.lstar_to_gray8(L_in))
    L_naive = predict_L(profile, naive_g)
    L_corr = predict_L(profile, res.gray[::step, ::step].astype(float))

    h, w = L_in.shape
    aspect = w / h
    fig = plt.figure(figsize=(3 * 3.6 * aspect + 4.6, 4.6), facecolor=SURFACE)
    outer = fig.add_gridspec(1, 2, width_ratios=[3 * aspect, 1.25 * min(aspect, 1.3) + 0.2], wspace=0.16)
    gs = outer[0, 0].subgridspec(1, 3, wspace=0.06)
    panels = [
        (L_in * ref / 100.0, "Your image"),
        (L_naive, "Engraved as-is (predicted)"),
        (L_corr, "Engraved with lasercal (predicted)"),
    ]
    for i, (L, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(show(L), cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(AXIS)

    ax = fig.add_subplot(outer[0, 1])
    _style(ax)
    Lr = np.linspace(0, 100, 401)
    ur = profile["usable_range"]
    naive = predict_L(profile, np.round(color.lstar_to_gray8(Lr)))
    corr = ur["L_min"] + (ur["L_max"] - ur["L_min"]) * Lr / 100
    ax.plot(Lr, naive, color=ORANGE, lw=2, label="as-is")
    ax.plot(Lr, corr, color=BLUE, lw=2, label="lasercal")
    ax.set_xlabel("image lightness L*")
    ax.set_ylabel("engraved lightness L*")
    ax.set_title("Tone response", loc="left", color=INK, fontsize=10)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK_2)

    md = profile["metadata"]
    fig.suptitle(
        f"{md.get('material') or 'material'}: {settings_text(md)}   ·   "
        f"{res.width_mm:.1f} × {res.height_mm:.1f} mm at {res.px_per_mm:g} px/mm",
        x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold",
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.14)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


MARKERS = ["o", "s", "^", "D", "v", "P"]
DASHES = ["-", (0, (5, 2)), (0, (1.5, 1.5)), (0, (6, 2, 1.5, 2)), (0, (3, 3)), (0, (8, 3))]


def plot_tradeoff(t, path: Path, title: str = "Tonal range vs engrave time", recommend=None) -> None:
    """Three panels: tones vs time (Pareto), energy-density collapse, energy-law exponent."""
    from matplotlib.lines import Line2D

    from .tradeoff import excess_energy

    S = t.settings
    speeds = sorted({s.speed for s in S})
    powers = sorted({s.power for s in S})
    ramp = (BLUE_RAMP[:: max(1, len(BLUE_RAMP) // max(len(speeds), 1))] + BLUE_RAMP)[: len(speeds)]
    col = {sp: ramp[len(speeds) - 1 - i] for i, sp in enumerate(speeds)}  # darker = slower
    mk = {pw: MARKERS[i % len(MARKERS)] for i, pw in enumerate(powers)}
    ls = {pw: DASHES[i % len(DASHES)] for i, pw in enumerate(powers)}

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17, 5.4), facecolor=SURFACE,
                                     gridspec_kw={"width_ratios": [1.25, 1.15, 0.85]})
    for ax in (a1, a2, a3):
        _style(ax)

    # A: tones vs time
    mins = np.array([s.seconds / 60 for s in S])
    front = sorted([s for s in S if s.pareto], key=lambda s: s.seconds)
    if len(front) > 1:
        a1.step([s.seconds / 60 for s in front], [s.tones for s in front], where="post", color=INK_2, lw=1,
                alpha=0.7, zorder=1)
    for s in S:
        a1.scatter(s.seconds / 60, s.tones, s=70, marker=mk[s.power], color=col[s.speed],
                   edgecolor=SURFACE, lw=1.5, zorder=3)
        a1.annotate(f"{s.speed:g}/{s.power:g}%", (s.seconds / 60, s.tones), xytext=(6, -3),
                    textcoords="offset points", fontsize=8, color=INK_2 if s.pareto else MUTED)
    if recommend is not None:
        a1.scatter(recommend.seconds / 60, recommend.tones, s=260, facecolor="none", edgecolor=INK, lw=1.3, zorder=4)
        a1.annotate("suggested", (recommend.seconds / 60, recommend.tones), xytext=(0, -22),
                    textcoords="offset points", ha="center", fontsize=9, color=INK)
    a1.set_xscale("log")
    a1.set_xlabel(f"estimated time for a {t.job.width_mm:g} × {t.job.height_mm:g} mm image (min, log)")
    a1.set_ylabel(f"distinguishable tones  (step = max({t.jnd:g} L*, 2σ))")
    a1.set_title("Range vs time  (line: Pareto frontier)", loc="left", color=INK, fontsize=11)
    a1.set_xlim(mins.min() / 1.35, mins.max() * 1.6)
    handles = [Line2D([], [], color=col[sp], lw=3, label=f"{sp:g} mm/s") for sp in speeds]
    handles += [Line2D([], [], color=MUTED, marker=mk[pw], ls="", ms=7, label=f"{pw:g}% power") for pw in powers]
    a1.legend(handles=handles, loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK_2)

    # B: energy collapse
    if t.P_th is not None:
        for s in S:
            x = excess_energy(s, t.P_th)
            m = x > 0
            if m.sum() < 2:
                continue
            a2.plot(x[m], s.forward_L[m], color=col[s.speed], ls=ls[s.power], lw=1.8)
        a2.set_xscale("log")
        a2.set_xlabel("energy above threshold  (P − P_th)·lpc / v   (log)")
        a2.set_ylabel("lightness L*")
        a2.set_title(f"Energy-density collapse  (P_th ≈ {t.P_th:.1f}%)", loc="left", color=INK, fontsize=11)
        h2 = [Line2D([], [], color=MUTED, ls=ls[pw], lw=1.8, label=f"{pw:g}% power") for pw in powers]
        a2.legend(handles=h2, loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK_2)
    else:
        a2.text(0.5, 0.5, "no physics fits in profiles", ha="center", transform=a2.transAxes, color=MUTED)

    # C: X0 vs speed
    pts = [s for s in S if s.X0]
    if pts:
        for s in pts:
            a3.scatter(s.speed, s.X0, s=60, marker=mk[s.power], color=col[s.speed], edgecolor=SURFACE, lw=1.5,
                       zorder=3)
        a3.set_xscale("log")
        a3.set_yscale("log")
        if t.beta is not None:
            v = np.geomspace(min(s.speed for s in pts) / 1.2, max(s.speed for s in pts) * 1.2, 50)
            lv = np.log([s.speed for s in pts])
            c = np.mean(np.log([s.X0 for s in pts]) + t.beta * lv)
            a3.plot(v, np.exp(c - t.beta * np.log(v)), color=ORANGE, lw=1.5, ls=(0, (4, 3)))
            se = f" ± {t.beta_se:.3f}" if t.beta_se is not None else ""
            verdict = ("≈ pure energy law" if abs(t.beta) < 2 * (t.beta_se or 0.05)
                       else ("slow passes lose heat" if t.beta > 0 else "fast passes less efficient"))
            a3.text(0.04, 0.05, f"β = {t.beta:.3f}{se}\n{verdict}", transform=a3.transAxes, fontsize=10,
                    color=INK_2, va="bottom")
        a3.set_xlabel("speed (mm/s, log)")
        a3.set_ylabel("characteristic energy X0  (log)")
        a3.set_title("Energy-law check", loc="left", color=INK, fontsize=11)

    from matplotlib.ticker import FuncFormatter, NullFormatter

    plain = FuncFormatter(lambda v, _: f"{v:g}")
    for ax in (a1, a2, a3):
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale == "log":
                axis.set_major_formatter(plain)
                axis.set_minor_formatter(NullFormatter())
    a1.set_xticks([v for v in (1, 2, 3, 5, 10, 20, 30, 60, 120, 240) if a1.get_xlim()[0] <= v <= a1.get_xlim()[1]])
    if pts:
        a3.set_xticks(speeds)
        lo_, hi_ = a3.get_ylim()
        a3.set_yticks([float(f"{v:.2g}") for v in np.geomspace(lo_ * 1.02, hi_ / 1.02, 4)])
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


GOOD = "#0ca30c"
CRITICAL = "#d03b3b"


def plot_verify(rep, path: Path, title: str | None = None) -> None:
    """Measured vs target lightness for a verification wedge, and the deviations."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1.1]})
    for ax in (a1, a2):
        _style(ax)

    lo = min(rep.L_target.min(), rep.patch_L.min()) - 3
    hi = max(rep.L_target.max(), rep.patch_L.max()) + 3
    xs = np.array([lo, hi])
    a1.fill_between(xs, xs - rep.tol, xs + rep.tol, color=ZONE, lw=0, zorder=0, label=f"±{rep.tol:.1f} L* tolerance")
    a1.plot(xs, xs, color=AXIS, lw=1, ls=(0, (2, 2)), zorder=1, label="target")
    tgt_of = dict(zip(rep.t, rep.L_target))
    a1.scatter([tgt_of[t] for t in rep.patch_t], rep.patch_L, s=14, color=MUTED, lw=0, alpha=0.8, zorder=2,
               label="patches")
    a1.errorbar(rep.L_target, rep.L_mean, yerr=np.nan_to_num(rep.L_sd), fmt="o", ms=6, color=BLUE,
                mec=SURFACE, mew=1.2, elinewidth=1, capsize=0, zorder=3, label="step mean")
    a1.set_xlim(lo, hi)
    a1.set_ylim(lo, hi)
    a1.set_aspect("equal")
    a1.set_xlabel("target lightness L*")
    a1.set_ylabel("measured lightness L*")
    a1.set_title("Measured vs target", loc="left", color=INK, fontsize=11)
    a1.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK_2)

    dev = rep.L_mean - rep.L_target
    a2.axhspan(-rep.tol, rep.tol, color=ZONE, lw=0, zorder=0)
    a2.axhline(0, color=AXIS, lw=1)
    a2.vlines(rep.t * 100, 0, dev, color=BLUE, lw=2, zorder=2)
    a2.scatter(rep.t * 100, dev, s=36, color=BLUE, edgecolor=SURFACE, lw=1.2, zorder=3)
    lim = max(rep.tol * 1.6, np.abs(dev).max() * 1.25)
    a2.set_ylim(-lim, lim)
    a2.set_xlim(-4, 104)
    a2.set_xlabel("desired lightness (% of usable range)")
    a2.set_ylabel("measured − target  (L*)")
    a2.set_title("Deviation per step", loc="left", color=INK, fontsize=11)

    status = "PASS" if rep.passed else "FAIL"
    mark = "✓" if rep.passed else "✗"
    head = title or f"Verification: {settings_text(rep.settings)}"
    fig.suptitle(head, x=0.01, y=0.985, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.905, f"{mark} {status}", color=GOOD if rep.passed else CRITICAL, fontsize=12,
             fontweight="bold", ha="left")
    fig.text(0.075, 0.905,
             f"max |dev| {rep.max_abs:.2f} L*  ·  RMS {rep.rms:.2f}  ·  R² {rep.r2:.4f}  ·  slope {rep.slope:.3f}  ·  "
             f"tolerance {rep.tol:.1f} L*", color=INK_2, fontsize=10, ha="left")
    if rep.diagnosis:
        fig.text(0.01, 0.01, "  ".join(rep.diagnosis), color=INK_2, fontsize=9, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
