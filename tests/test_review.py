"""Mistakes that once gave a wrong answer without an error."""
import numpy as np
import pytest
from scipy.stats import spearmanr

import omnipower as op

X, Y = op.Normal(features=12), op.Normal(features=10)
THREE = {("X1", "Y1"): .30, ("X2", "Y2"): -.40, ("X3", "Y3"): .50}


def one(**kwargs):
    return op.plan_correlation(op.Normal(), op.Normal(), **kwargs)


def test_correction_returning_true_false():
    s = op.plan_correlation(X, Y, pairs=THREE, correction=lambda p: p < .001)
    with pytest.raises(ValueError, match="True/False"):
        s.estimate_power(50, simulations=5)


def test_test_returning_true_false():
    s = one(rho=.4, test=lambda x, y, pairs: {
        (a, b): spearmanr(x[a], y[b]).pvalue < .05 for a, b in pairs})
    with pytest.raises(ValueError, match="True/False"):
        s.estimate_power(50, simulations=5)


@pytest.mark.parametrize("method", ["simulation", "formula"])
def test_computed_cutoffs_keep_links_on_the_boundary(method):
    s = op.plan_correlation(X, Y, pairs=THREE, correction="bonferroni")
    r = s.estimate_power(100, cutoffs=np.arange(.1, .6, .1), method=method, simulations=50)
    assert {c: v.n_targets for c, v in r.by_cutoff.items()} == {.1: 3, .2: 3, .3: 3, .4: 2, .5: 1}
    assert r.by_cutoff[.3].power == pytest.approx(r.by_cutoff[.1].power)


def test_computed_rho_meets_its_cutoff():
    for method in ("simulation", "formula"):
        r = one(rho=.7 - .4).estimate_power(50, cutoffs=[.3], method=method, simulations=20)
        assert r.power > 0 and r.by_cutoff[.3].n_targets == 1


def test_first_crossing_rejects_percent():
    with pytest.raises(ValueError, match="0.8"):
        one(rho=.4).estimate_power_curve([50, 100], method="formula").first_crossing(80)


def test_search_does_not_stop_at_a_tiny_study():
    s = one(rho=.95, test=lambda x, y, pairs: {
        (a, b): spearmanr(x[a], y[b]).pvalue for a, b in pairs})
    assert s.estimate_sample_size(.7, simulations=50).n >= 10
    assert s.estimate_power(3, simulations=5).n == 3


def test_scale_is_printed_whenever_given():
    text = str(one(rho=.4, effect_scale="observed").estimate_power(50, method="formula"))
    assert "observed" in text and "no assay noise" not in text


@pytest.mark.parametrize("rho", [.1, .15, .2])
def test_formula_finds_the_smallest_n(rho):
    s = one(rho=rho)
    n = s.estimate_sample_size(method="formula").n
    assert s.estimate_power(n - 1, method="formula").power < .8


def test_custom_test_must_return_single_numbers():
    def study(wrap):
        return op.plan_correlation(
            op.Normal(), op.Normal(features=2), pairs={("X1", "Y1"): .5}, correction=None,
            test=lambda x, y, pairs: {k: wrap(p) for k, p in zip(pairs, [.001, .9])})
    r = study(float).estimate_power(20, simulations=2)
    assert (r.power, r.fdr, r.fwer) == (1, 0, 0)
    with pytest.raises(ValueError, match="one number per pair"):
        study(lambda p: [p]).estimate_power(20, simulations=2)
