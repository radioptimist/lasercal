"""Dynamic range vs engrave time across a speed x power sweep.

Inputs are the per-coupon profiles written by ``lasercal fit``.

Tonal range
-----------
``dL = L_max - L_min`` is the usable lightness range. How many tones it holds
depends on how finely they can be told apart, which is limited both by vision
(a just-noticeable difference of about ``JND = 2.3`` CIELAB units) and by the
material itself: two levels closer than about twice the repeat-to-repeat
scatter ``sigma`` are not reliably different on the wood. So::

    step  = max(JND, 2 sigma)
    tones = 1 + dL / step

Engrave time (estimate)
-----------------------
For a reference raster job ``W x H`` mm at ``lpc`` lines/cm, scanned
bidirectionally::

    lines  = H * lpc / 10
    t_line = (W + 2 o) / v                 with overscan o mm per end, or
    t_line = W / v + 2 v / a               with acceleration a mm/s^2
    T      = lines * t_line

Only ratios matter for choosing settings. For absolute minutes, compare with
XCS's own estimate for the same job, then tune ``--overscan-mm`` or ``--accel``.

Pareto frontier
---------------
A setting is on the frontier if no other setting is at least as fast *and*
has at least as many tones, while being strictly better in one of the two.

Energy-density collapse
-----------------------
The commanded power above the firing threshold, per unit area, is
proportional to::

    x(g) = (P u - P_th) * lpc / v        u = 1 - g/255,  P = job power %

in units of %·(lines/cm)/(mm/s). If the burn depended only on absorbed energy,
every coupon's curve L(x) would fall on one master curve.

The departure from the energy law is measured with one *global* model fit to
all coupons at once. Burn depth, steepness and firing threshold are material
and tube constants, so they are shared::

    L = L*( Yw (1 - B D) ),   D = 1 - exp(-(x / X(v))^k),   X(v) = X_ref (v/100)^(-beta)

The six parameters are ``Yw, B, k, P_th, X_ref, beta``, fit by weighted
nonlinear least squares, with the standard error of ``beta`` taken from the
Jacobian. ``beta = 0`` is a pure energy law. ``beta > 0`` means slow passes
are less efficient per joule (heat diffuses away before it chars). Sharing
``B`` and ``k`` matters: a single coupon that never reaches full burn cannot
separate burn depth from energy scale, which biases per-coupon estimates.
For display, each coupon's own characteristic energy ``X0`` is refit with the
shared constants held fixed.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .profile import load_profile

JND = 2.3


@dataclass
class JobModel:
    width_mm: float = 100.0
    height_mm: float = 100.0
    overscan_mm: float = 2.0
    accel_mm_s2: float | None = None

    def seconds(self, speed: float, lpc: float) -> float:
        lines = self.height_mm * lpc / 10.0
        if self.accel_mm_s2:
            t_line = self.width_mm / speed + 2.0 * speed / self.accel_mm_s2
        else:
            t_line = (self.width_mm + 2.0 * self.overscan_mm) / speed
        return lines * t_line


@dataclass
class Setting:
    path: str
    coupon: int | None
    speed: float
    power: float
    lpc: float
    dL: float
    L_min: float
    L_max: float
    sigma: float
    tones: float
    seconds: float
    param: dict | None
    forward_g: np.ndarray
    forward_L: np.ndarray
    levels: np.ndarray
    L_mean: np.ndarray
    n: np.ndarray
    pareto: bool = False
    X0: float | None = None

    @property
    def label(self) -> str:
        return f"{self.speed:g} mm/s, {self.power:g}%"


@dataclass
class Tradeoff:
    settings: list[Setting]
    job: JobModel
    jnd: float
    P_th: float | None
    beta: float | None
    beta_se: float | None
    notes: list[str] = field(default_factory=list)

    def recommend(self, min_fraction: float = 0.9) -> Setting:
        """Fastest setting with at least ``min_fraction`` of the best tone count."""
        best = max(s.tones for s in self.settings)
        ok = [s for s in self.settings if s.tones >= min_fraction * best]
        return min(ok, key=lambda s: (s.seconds, -s.tones))


def pareto_flags(times, values) -> list[bool]:
    t, v = np.asarray(times, float), np.asarray(values, float)
    flags = []
    for i in range(len(t)):
        dominated = np.any((t <= t[i]) & (v >= v[i]) & ((t < t[i]) | (v > v[i])))
        flags.append(not bool(dominated))
    return flags


def analyse(profiles: list[tuple[str, dict]], job: JobModel | None = None, jnd: float = JND) -> Tradeoff:
    job = job or JobModel()
    settings: list[Setting] = []
    notes: list[str] = []
    for path, p in profiles:
        md = p["metadata"]
        if md.get("speed_mm_s") is None or md.get("power_pct") is None or md.get("lines_per_cm") is None:
            raise ValueError(f"{path}: speed, power and lines/cm must be recorded (use 'fit --speed/--power/--lines-per-cm')")
        ur = p["usable_range"]
        sigma = float(p.get("noise", {}).get("repeat_sd_L") or 0.0)
        step = max(jnd, 2.0 * sigma)
        settings.append(
            Setting(
                path=str(path), coupon=md.get("coupon"), speed=float(md["speed_mm_s"]), power=float(md["power_pct"]),
                lpc=float(md["lines_per_cm"]), dL=float(ur["dL"]), L_min=float(ur["L_min"]), L_max=float(ur["L_max"]),
                sigma=sigma, tones=1.0 + float(ur["dL"]) / step,
                seconds=job.seconds(float(md["speed_mm_s"]), float(md["lines_per_cm"])),
                param=(p.get("fit_quality") or {}).get("parametric"),
                forward_g=np.asarray(p["forward_curve"]["g"], float),
                forward_L=np.asarray(p["forward_curve"]["L"], float),
                levels=np.array([m["level"] for m in p["measurements"]], float),
                L_mean=np.array([m["L"] for m in p["measurements"]], float),
                n=np.array([m["n"] for m in p["measurements"]], float),
            )
        )
    if not settings:
        raise ValueError("no profiles given")
    for s, f in zip(settings, pareto_flags([s.seconds for s in settings], [s.tones for s in settings])):
        s.pareto = f

    P_th = beta = beta_se = None
    if len({s.speed for s in settings}) >= 2:
        gf = global_energy_fit(settings)
        if gf is not None:
            P_th, beta, beta_se = gf["P_th"], gf["beta"], gf["beta_se"]
            if len({s.speed for s in settings}) < 3:
                notes.append("only 2 speeds: beta is determined but untestable; add a third speed")
    else:
        notes.append("need at least 2 different speeds to estimate the energy-law exponent beta")
    if P_th is None:
        with_p = [s for s in settings if s.param and s.param.get("u_th") is not None]
        P_th = float(np.median([s.param["u_th"] * s.power for s in with_p])) if with_p else None
    return Tradeoff(settings, job, jnd, P_th, beta, beta_se, notes)


def _burn_L(x, Yw, B, k, X):
    from . import color

    D = 1.0 - np.exp(-np.power(np.clip(x, 0, None) / X, k))
    return color.y_to_lstar(np.clip(Yw * (1.0 - B * D), 1e-6, None))


def global_energy_fit(settings: list[Setting], v_ref: float = 100.0) -> dict | None:
    """Joint fit of all coupons: shared (Yw, B, k, P_th), X(v) = X_ref (v/v_ref)^-beta.

    Also sets each setting's ``X0`` (its own energy scale, shared constants fixed).
    """
    from scipy.optimize import least_squares

    P = np.concatenate([np.full(len(s.levels), s.power) for s in settings])
    v = np.concatenate([np.full(len(s.levels), s.speed) for s in settings])
    lpc = np.concatenate([np.full(len(s.levels), s.lpc) for s in settings])
    u = 1.0 - np.concatenate([s.levels for s in settings]) / 255.0
    L = np.concatenate([s.L_mean for s in settings])
    sw = np.sqrt(np.concatenate([s.n for s in settings]))
    ok = np.isfinite(L)
    P, v, lpc, u, L, sw = P[ok], v[ok], lpc[ok], u[ok], L[ok], sw[ok]

    def model(p, P=P, v=v, lpc=lpc, u=u):
        Yw, B, k, P_th, logX, beta = p
        x = (P * u - P_th) * lpc / v
        return _burn_L(x, Yw, B, k, np.exp(logX) * (v / v_ref) ** (-beta))

    def resid(p):
        return sw * (model(p) - L)

    from . import color

    # Initial burn depth from the most extreme measured lightness (darkest for
    # wood, lightest for slate); unburned material is L* = 100, i.e. Y = 1.
    extreme = np.min(L) if np.mean(L) <= 100 else np.max(L)
    B0 = 1.0 - color.lstar_to_y(extreme)
    B0 = float(np.clip(B0, -5, 0.98)) if abs(B0) > 1e-3 else 0.5
    x_scale = float(np.median(P * lpc / v))
    lo = [0.5, -10.0, 0.3, 0.0, np.log(1e-6 * x_scale), -2.0]
    hi = [1.5, 0.999, 10.0, 99.0, np.log(1e3 * x_scale), 2.0]
    best = None
    for P_th0 in (2.0, 8.0, 15.0, 25.0):
        for fx in (0.1, 0.5):
            x0 = np.clip([1.0, B0, 1.5, P_th0, np.log(fx * x_scale), 0.0], np.array(lo) + 1e-6, np.array(hi) - 1e-6)
            try:
                r = least_squares(resid, x0, bounds=(lo, hi), max_nfev=2000)
            except ValueError:
                continue
            if best is None or r.cost < best.cost:
                best = r
    if best is None:
        return None
    p = best.x
    dof = max(len(L) - len(p), 1)
    s2 = 2 * best.cost / dof
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac) * s2
        beta_se = float(np.sqrt(cov[5, 5]))
    except np.linalg.LinAlgError:
        beta_se = None
    Yw, B, k, P_th, logX, beta = p

    # Per-coupon X0 with shared constants fixed (for display).
    for s in settings:
        m = np.isfinite(s.L_mean)
        x = (s.power * (1 - s.levels[m] / 255.0) - P_th) * s.lpc / s.speed
        w = np.sqrt(s.n[m])

        def r1(q, x=x, Lm=s.L_mean[m], w=w):
            return w * (_burn_L(x, Yw, B, k, np.exp(q[0])) - Lm)

        q0 = [logX - beta * np.log(s.speed / v_ref)]
        try:
            s.X0 = float(np.exp(least_squares(r1, q0).x[0]))
        except ValueError:
            s.X0 = None
    return {"Yw": float(Yw), "B": float(B), "k": float(k), "P_th": float(P_th), "X_ref": float(np.exp(logX)),
            "beta": float(beta), "beta_se": beta_se, "rmse": float(np.sqrt(s2))}


def excess_energy(s: Setting, P_th: float) -> np.ndarray:
    """x(g) = (P u - P_th) lpc / v for each g of the forward curve (may be <= 0)."""
    u = 1.0 - s.forward_g / 255.0
    return (s.power * u - P_th) * s.lpc / s.speed


def load_profiles(paths) -> list[tuple[str, dict]]:
    return [(str(p), load_profile(p)) for p in paths]


def write_csv(t: Tradeoff, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["speed_mm_s", "power_pct", "lines_per_cm", "dL", "L_min", "L_max", "repeat_sd_L", "tones",
              "job_seconds", "pareto", "X0", "profile"]
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fields)
        wr.writeheader()
        for s in sorted(t.settings, key=lambda s: (s.power, s.speed)):
            wr.writerow({
                "speed_mm_s": s.speed, "power_pct": s.power, "lines_per_cm": s.lpc, "dL": round(s.dL, 2),
                "L_min": round(s.L_min, 2), "L_max": round(s.L_max, 2), "repeat_sd_L": round(s.sigma, 3),
                "tones": round(s.tones, 1), "job_seconds": round(s.seconds, 1), "pareto": int(s.pareto),
                "X0": None if s.X0 is None else round(s.X0, 4), "profile": s.path,
            })
