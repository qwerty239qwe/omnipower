"""The fast paths must give exactly the answers of the slow ones."""

import threading

import numpy as np
import pytest
from scipy import stats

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
