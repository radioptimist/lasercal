import csv
import json

import numpy as np
import pytest

from lasercal.cli import main
from lasercal.fit import fit_curve
from lasercal.profile import profile_from_fit
from lasercal.simulate import get_material
from lasercal.target import patch_levels
from lasercal.tradeoff import JobModel, analyse, pareto_flags

SPEEDS = (100, 200, 400)
POWERS = (30, 60)


def sweep_profiles(beta=0.15, noise=0.3, seed=0):
    m = get_material("basswood", beta=beta)
    rng = np.random.default_rng(seed)
    g = np.repeat(patch_levels(32), 2).astype(float)
    out = []
    for k, (pw, sp) in enumerate((p, s) for p in POWERS for s in SPEEDS):
        L = m.true_curve(sp, pw, 100, g) + noise * rng.standard_normal(g.size)
        fit = fit_curve(g, L, {"speed_mm_s": sp, "power_pct": pw, "lines_per_cm": 100}, k)
        out.append((f"c{k}.json", profile_from_fit(fit)))
    return out


def test_pareto_flags():
    #        fast/few  slow/many  slow/few (dominated)  fast/many (dominates first)
    assert pareto_flags([1, 4, 4, 1], [5, 9, 6, 7]) == [False, True, False, True]
    assert pareto_flags([1, 1], [3, 3]) == [True, True]  # ties don't dominate


def test_job_time_model():
    assert JobModel(100, 100, overscan_mm=2).seconds(100, 100) == pytest.approx(1000 * 104 / 100)
    # Acceleration: each line pays v/a twice.
    assert JobModel(100, 50, accel_mm_s2=1000).seconds(200, 100) == pytest.approx(500 * (0.5 + 0.4))
    # Twice the speed, about half the time.
    j = JobModel()
    assert j.seconds(400, 100) / j.seconds(200, 100) == pytest.approx(0.5)


@pytest.mark.parametrize("beta", [0.0, 0.15, 0.3])
def test_global_fit_recovers_energy_law_exponent(beta):
    t = analyse(sweep_profiles(beta=beta))
    assert t.beta == pytest.approx(beta, abs=0.03)
    assert t.beta_se is not None and t.beta_se < 0.03
    assert t.P_th == pytest.approx(10.0, abs=1.0)  # simulator's firing threshold


def test_tones_frontier_and_recommendation():
    t = analyse(sweep_profiles())
    by = {(s.speed, s.power): s for s in t.settings}
    # More energy -> more range; 60% dominates 30% at the same speed (same time, more tones).
    assert by[(100, 60)].tones > by[(400, 30)].tones
    for sp in SPEEDS:
        assert by[(sp, 60)].pareto and not by[(sp, 30)].pareto
    rec = t.recommend(0.9)
    best = max(s.tones for s in t.settings)
    assert rec.tones >= 0.9 * best
    assert all(s.seconds >= rec.seconds for s in t.settings if s.tones >= 0.9 * best)
    # Noise widens the tone step: tones = 1 + dL / max(2.3, 2 sigma).
    s = by[(200, 60)]
    assert s.tones == pytest.approx(1 + s.dL / max(2.3, 2 * s.sigma))


def test_requires_settings():
    path, prof = sweep_profiles()[0]
    prof["metadata"]["speed_mm_s"] = None
    with pytest.raises(ValueError, match="speed"):
        analyse([(path, prof)])


def test_cli(tmp_path):
    paths = []
    for name, prof in sweep_profiles():
        p = tmp_path / name
        p.write_text(json.dumps(prof))
        paths.append(str(p))
    rc = main(["tradeoff", "--profiles", *paths, "--out", str(tmp_path / "t.png"), "--title", "test"])
    assert rc == 0
    assert (tmp_path / "t.png").exists()
    rows = list(csv.DictReader(open(tmp_path / "t.csv")))
    assert len(rows) == 6 and {"tones", "job_seconds", "pareto", "X0"} <= rows[0].keys()
