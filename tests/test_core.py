import numpy as np
import pytest

import curves
import optimizer as op
import synth
from third_party import planner


def test_curves_zero_at_zero_and_increasing():
    x = np.linspace(0, 1e6, 50)
    for f, p in ((curves.hill, (0.8, 2e5, 1.5)), (curves.log_curve, (0.3, 5e4)), (curves.exp_curve, (0.6, 1e5))):
        y = f(x, *p)
        assert y[0] == pytest.approx(0)
        assert np.all(np.diff(y) > 0)


def test_fit_recovers_known_hill():
    x = np.linspace(1e4, 4e5, 80)
    y = curves.hill(x, 0.7, 1.5e5, 1.8)
    fit = curves.fit_curve("hill", x, y)
    assert fit.r2 > 0.9999
    assert fit.params[1] == pytest.approx(1.5e5, rel=1e-2)
    assert fit.params[2] == pytest.approx(1.8, rel=1e-2)


def test_synthetic_data_is_reproducible():
    a, b = synth.observe(), synth.observe()
    for n in a:
        np.testing.assert_array_equal(a[n][0], b[n][0])
        np.testing.assert_array_equal(a[n][1], b[n][1])


def test_truth_matches_ctv_planner_nbd():
    ch = synth.CHANNELS[0]
    spend = 120_000
    mean = spend / ch.cpm * 1000 / synth.UNIVERSE
    assert synth.true_reach(ch, spend)[0] == pytest.approx(planner.reach_share(mean, "nbd", ch.k))


def test_combined_is_sainsbury():
    f = [lambda x: np.full_like(x, 0.3, dtype=float), lambda x: np.full_like(x, 0.5, dtype=float)]
    assert op.combined(f, [1.0, 1.0]) == pytest.approx(planner.combined_reach([0.3, 0.5]))


def test_optimiser_respects_budget_and_beats_equal_split():
    truth = [lambda x, ch=ch: synth.true_reach(ch, x) for ch in synth.CHANNELS]
    budget = 300_000
    plan = op.optimise(truth, budget, n_starts=4)
    assert plan.sum() == pytest.approx(budget)
    assert np.all(plan >= 0)
    equal = np.full(4, budget / 4)
    assert op.combined(truth, plan) >= op.combined(truth, equal) - 1e-9


def test_optimiser_finds_obvious_answer():
    # identical channels and concave curves: the best split is the equal split
    f = lambda x: curves.exp_curve(x, 0.5, 1e5)
    plan = op.optimise([f, f, f], 300_000, n_starts=4)
    np.testing.assert_allclose(plan, 100_000, rtol=1e-3)


def test_robust_plan_worst_loss_not_above_single_curve_plans():
    data = synth.observe()
    names = [c.name for c in synth.CHANNELS]
    fits = {n: curves.fit_all(*data[n]) for n in names}
    worlds = [[fits[n][c] for n in names] for c in curves.CURVES]
    budget = 300_000
    best = [op.combined(w, op.optimise(w, budget, 4)) for w in worlds]

    def worst(x):
        return max(b - op.combined(w, x) for w, b in zip(worlds, best))

    robust = op.optimise_minimax_regret(worlds, budget, n_starts=4)
    singles = [op.optimise(w, budget, 4) for w in worlds]
    assert worst(robust) <= min(worst(s) for s in singles) + 1e-6


def test_experiment_quick_runs(tmp_path, monkeypatch):
    import experiment
    monkeypatch.setattr(experiment, "DOCS", tmp_path)
    res = experiment.run(quick=True)
    for f in ("curves.png", "allocation.png", "regret.png", "budget_sweep.png", "results.md", "results.json"):
        assert (tmp_path / f).exists()
    for b, reg in res["regret_points"].items():
        for p, row in reg.items():
            assert all(v >= -1e-6 for v in row.values())
