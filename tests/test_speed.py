"""The fast paths must give exactly the answers of the slow ones."""

import threading

import numpy as np
import pytest
from scipy import stats

import omnipower as op
from omnipower import Normal, plan_correlation, simulation
from omnipower.simulation import reject, spearman


def textbook(p, alpha, correction):
    """Adjusted p-values over the whole family, nothing skipped."""
    m = len(p)
    if correction is None:
        return p <= alpha
    if correction == "bonferroni":
        return p * m <= alpha
    if correction == "holm":
        order = np.argsort(p)
        adjusted = np.empty(m)
        adjusted[order] = np.maximum.accumulate(p[order] * np.arange(m, 0, -1))
        return adjusted <= alpha
    return stats.false_discovery_control(p, method=correction) <= alpha


@pytest.mark.parametrize("correction", ["bh", "by", "bonferroni", "holm", None])
def test_skipping_hopeless_pairs_changes_no_finding(correction):
    rng = np.random.default_rng(3)
    tested = tuple(v.ravel() for v in np.indices((12, 15)))
    found = 0
    for n in (10, 40, 90):
        for alpha in (0.01, 0.05, 0.3):
            for _ in range(20):
                x, y = rng.standard_normal((n, 12)), rng.standard_normal((n, 15))
                y[:, :6] += 0.8 * x[:, :6]
                want = textbook(spearman(x, y, tested), alpha, correction)
                got = reject(spearman(x, y, tested, cap=alpha), alpha, correction)
                assert (got == want).all()
                found += want.sum()
    assert found > 100


def test_threads_do_not_change_the_answer(monkeypatch):
    monkeypatch.setattr(simulation, "THREADS_FROM", 1)
    study = plan_correlation(Normal(features=30), Normal(features=40), rho=0.5)
    threaded = study.estimate_power(40, simulations=60, seed=4)
    monkeypatch.setattr(simulation, "THREADS_FROM", 10**9)
    assert study.estimate_power(40, simulations=60, seed=4) == threaded


@pytest.mark.parametrize("kind", ["test", "correction"])
def test_user_functions_stay_on_the_callers_thread(monkeypatch, kind):
    """They may not be safe to run at the same time."""
    monkeypatch.setattr(simulation, "THREADS_FROM", 1)
    seen = set()

    def test(x, y, pairs):
        seen.add(threading.get_ident())
        return dict.fromkeys(pairs, 0.5)

    def correction(p):
        seen.add(threading.get_ident())
        assert (p < 1).any() and np.unique(p).size == p.size  # nothing skipped
        return p

    study = plan_correlation(Normal(features=3), Normal(features=3), rho=0.5,
                             partner_fraction=0.3, **{kind: locals()[kind]})
    study.estimate_power(20, simulations=20)
    assert seen == {threading.get_ident()}


STUDIES = {
    "pair": op.plan_correlation(op.Normal(), op.Normal(), rho=.5),
    "panel": op.plan_correlation(op.Normal(features=20), op.Normal(features=15), rho=.6),
    "groups": op.plan_comparison(op.Proteomics(.5, 40), fold_change=1.6),
    "yes or no": op.plan_comparison(op.Binary(.3), odds_ratio=4),
}


@pytest.mark.parametrize("name", STUDIES)
def test_search_that_stops_early_finds_the_same_n(monkeypatch, name):
    fast = STUDIES[name].estimate_sample_size(simulations=600)
    monkeypatch.setattr(simulation, "_clear", lambda *a: False)
    full = STUDIES[name].estimate_sample_size(simulations=600)
    assert fast.n == full.n and fast.power == full.power and fast.simulations == 600
    assert [r.n for r in fast.tried] == [r.n for r in full.tried]
    assert {r.simulations for r in full.tried} == {600}
    assert sum(r.simulations for r in fast.tried) < .9 * sum(r.simulations for r in full.tried)


def test_clear_only_when_beyond_doubt():
    half = np.tile([0., 1.], 50)
    assert not simulation._clear(half, .6) and simulation._clear(half, .8)
    assert not simulation._clear(np.zeros(100), .05)    # 1 in 170 such studies has 5% power
    assert simulation._clear(np.zeros(100), .8) and not simulation._clear(np.full(100, np.nan), .8)


def test_stopping_early_rarely_errs():
    rng, wrong = np.random.default_rng(0), 0
    for power in (.7, .76, .84, .9):        # target .8, looks at 100, 200, 400 and 800
        for _ in range(500):
            scores = (rng.random(1000) < power).astype(float)
            for b in (100, 200, 400, 800):
                if simulation._clear(scores[:b], .8):
                    wrong += (scores[:b].mean() > .8) != (power > .8)
                    break
    assert wrong <= 2       # of 2,000 searches


def test_detectable_effect_reports_every_simulation():
    study = op.plan_comparison(op.Normal())
    assert study.estimate_detectable_effect(40, simulations=300).simulations == 300
    assert study.estimate_detectable_effect(400, power=.05, simulations=300).simulations == 300


def test_ranks_with_and_without_ties():
    rng = np.random.default_rng(0)
    v = np.c_[rng.normal(size=(30, 3)), rng.poisson(2, (30, 3)), np.ones(30)]
    r = stats.rankdata(v, axis=0) - 15.5
    size = np.sqrt((r**2).sum(0))
    assert (simulation._unit_ranks(v) == r / np.where(size > 0, size, 1)).all()


def test_order_of_tested_pairs_does_not_matter():
    x, y, links = op.Normal(features=4), op.Normal(features=3), {("X1", "Y2"): .6, ("X3", "Y1"): .5}
    grid = [(f"X{i}", f"Y{j}") for i in range(1, 5) for j in range(1, 4)]
    plans = [op.plan_correlation(x, y, pairs=links, tested_pairs=t) for t in (None, grid, grid[::-1])]
    assert [p.design.whole for p in plans] == [True, True, False]
    a, b, c = (p.estimate_power(30, simulations=50) for p in plans)
    assert a.power == b.power == c.power and a.fdr == b.fdr == c.fdr


@pytest.mark.parametrize("correction", ["bh", "by", "holm", "bonferroni"])
@pytest.mark.parametrize("links", [0, 5, 60])
def test_p_values_left_out_could_not_be_significant(correction, links):
    rng = np.random.default_rng(links)
    for n in (8, 30):
        x, y = rng.normal(size=(n, 12)), rng.normal(size=(n, 10))
        y[:, :links // 6] += 2 * x[:, :links // 6]
        if links == 60:     # nearly everything is linked
            x, y = x + 3 * x[:, :1], y + 3 * x[:, :1]
        for test in (simulation.spearman, simulation.pearson):
            every = simulation.reject(test(x, y, None), .05, correction)
            assert (simulation.reject(test(x, y, None, .05, True), .05, correction) == every).all()
