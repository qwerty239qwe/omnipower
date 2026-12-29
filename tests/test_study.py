import time

import numpy as np
import pytest

import omnipower as op

X, Y = op.Normal(features=12), op.Normal(features=10)
THREE = {("X1", "Y1"): .30, ("X2", "Y2"): -.40, ("X3", "Y3"): .50}
study = op.plan_correlation(X, Y, pairs=THREE)


def test_three_pair_example():
    r = study.estimate_power(100, cutoffs=[.30, .40])
    assert r.by_cutoff[.30].power == pytest.approx(.73, abs=.03)
    assert r.by_cutoff[.40].power == pytest.approx(.886, abs=.03)
    assert r.by_cutoff[.40].n_targets == 2 and r.fdr < .08


def test_adding_a_cutoff_changes_nothing_else():
    a = study.estimate_power(50, cutoffs=[.40], simulations=50)
    b = study.estimate_power(50, cutoffs=[.30, .40], simulations=50)
    assert a.by_cutoff[.40] == b.by_cutoff[.40] and a.fdr == b.fdr


def test_seed():
    a, b, c = (study.estimate_power(50, simulations=50, seed=s) for s in (0, 0, 1))
    assert a == b and a.power != c.power


def test_power_shortcut():
    assert study.estimate_power(50, simulations=20).power >= 0
    with pytest.raises(ValueError, match="one of the cutoffs"):
        study.estimate_power(50, cutoffs=[.3, .4], simulations=20).power


def test_cutoff_above_all_effects_is_undefined():
    r = study.estimate_power(50, cutoffs=[.9], simulations=20)
    assert np.isnan(r.power) and "undefined" in str(r)


def test_complete_null():
    r = op.plan_correlation(X, Y, pairs={}).estimate_power(100)
    assert np.isnan(r.power) and r.fdr == r.fwer == r.p_any_rejection
    assert .02 < r.fdr < .09 and r.fdr_ci[0] < r.fdr < r.fdr_ci[1]


def test_no_nulls_means_no_fdr():
    r = op.plan_correlation(op.Normal(), op.Normal(), rho=.4).estimate_power(50, simulations=20)
    assert r.fdr is None and "fdr" in r.unavailable


def test_perfect_streak_still_has_an_interval():
    r = op.plan_correlation(op.Normal(), op.Normal(), rho=.95).estimate_power(100, simulations=100)
    assert r.power == 1 and r.by_cutoff[None].power_ci[0] < 1


def test_dropout():
    r = op.plan_correlation(X, Y, pairs=THREE, dropout=.15).estimate_power(85, simulations=20)
    assert (r.n, r.n_total, r.n_recruited) == (85, 85, 100)


def test_correction_changes_the_answer():
    power = {c: op.plan_correlation(X, Y, pairs=THREE, correction=c)
             .estimate_power(60, simulations=200).power for c in ("bonferroni", "bh", None)}
    assert power["bonferroni"] < power["bh"] < power[None]


def test_untested_links_do_not_count():
    s = op.plan_correlation(X, Y, pairs=THREE, tested_pairs=[("X3", "Y3"), ("X9", "Y9")])
    r = s.estimate_power(60, simulations=50)
    assert r.by_cutoff[None].n_targets == 1 and r.family_size == 2


def test_large_panel_replicate_is_fast():
    s = op.plan_correlation(op.Normal(features=268), op.Normal(features=266), rho=.4)
    s.estimate_power(100, simulations=1)
    start = time.perf_counter()
    assert s.estimate_power(100, simulations=1).family_size == 71_288
    assert time.perf_counter() - start < 2


def test_printing_names_the_assumptions():
    text = str(op.plan_correlation(op.Normal(features=12), Y, rho=.4, partner_fraction=.3,
                                   reliability=(.9, .9), effect_scale="underlying",
                                   correction="holm").estimate_power(50, simulations=20))
    for part in ("50", "%", "holm", "120", "underlying"):
        assert part in text
    assert "no assay noise" in str(study.estimate_power(50, simulations=20))


@pytest.mark.parametrize("n", [5, 50.5, -1, np.nan])
def test_bad_n(n):
    with pytest.raises(ValueError, match="n must be"):
        study.estimate_power(n)


@pytest.mark.parametrize("kwargs", [
    dict(method="exact"), dict(simulations=0), dict(cutoffs=[]), dict(cutoffs=[40]),
    dict(seed=-1)])
def test_bad_options(kwargs):
    with pytest.raises(ValueError):
        study.estimate_power(50, **kwargs)


def test_needs_an_effect():
    with pytest.raises(ValueError, match="rho"):
        op.plan_correlation(X, Y, partner_fraction=.3).estimate_power(50)


def test_interval_with_a_single_replicate():
    low, high = study.estimate_power(60, simulations=1).by_cutoff[None].power_ci
    assert 0 <= low < high <= 1
