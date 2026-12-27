"""Findings of the whole-project review of 2026-12-26."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, fisher_exact

import omnipower as op

RNG = np.random.default_rng


def twice(scale=1.0):
    rng = RNG(17)
    x = np.tile(rng.normal(size=(100, 1)), (2, 1)) + .1 * rng.normal(size=(200, 1))
    return op.Normal.from_pilot(scale * x, groups=np.repeat([0, 1], 100),
                                person=np.tile(np.arange(100), 2))


@pytest.mark.parametrize("scale", [1e-9, .01, 1e6])
def test_units_do_not_matter(scale):
    a, b = twice(), twice(scale)
    assert b.within == pytest.approx(a.within, rel=1e-9)
    assert b.redrawn(RNG(1)).within == pytest.approx(a.redrawn(RNG(1)).within, rel=1e-9)
    power = [op.plan_comparison(v, paired=True, cohens_d=.1).estimate_power(
        20, simulations=100).power for v in (a, b)]
    assert power[0] == power[1] > .8


def test_low_counts_say_what_within_person_means():
    s = op.plan_comparison(op.RNASeq(5, .3), paired=True, within_person=.7, fold_change=2)
    assert "before counting noise" in str(s.estimate_power(10, simulations=5))


def two_pilots():
    rng = RNG(42)
    return (op.Normal.from_pilot(rng.normal(size=(200, 1)) + .1 * rng.normal(size=(200, 3))),
            op.Normal.from_pilot(rng.normal(size=(200, 3))))


@pytest.mark.parametrize("layers, pair", [
    (two_pilots(), (1, 1)), (two_pilots()[:1] * 2, (1, 2)), (two_pilots()[1:] * 2, (1, 2))])
def test_order_of_equal_sized_pilots(layers, pair):
    x, y = layers
    i, j = pair
    a = op.plan_correlation(x, y, pairs={(f"X{i}", f"Y{j}"): .45}).design.truth(None)
    b = op.plan_correlation(y, x, pairs={(f"X{j}", f"Y{i}"): .45}).design.truth(None)
    shape = x.n_features, y.n_features
    np.testing.assert_allclose(a[1].reshape(shape), b[1].reshape(shape[::-1]).T, atol=1e-12)
    np.testing.assert_array_equal(a[2].reshape(shape), b[2].reshape(shape[::-1]).T)


def test_fisher_skips_no_n():
    s = op.plan_comparison(op.Binary(.14), odds_ratio=86 / 11, ratio=.1)
    r = s.estimate_sample_size(method="formula")
    assert r.n == 115
    n, m, odds = 115, 12, 86 / 11 * .14 / .86
    a, b = binom.pmf(np.arange(n + 1), n, odds / (1 + odds)), binom.pmf(np.arange(m + 1), m, .14)
    want = sum(a[x] * b[y] for x in range(n + 1) for y in range(m + 1)
               if a[x] * b[y] > 1e-12 and fisher_exact([[x, n - x], [y, m - y]])[1] <= .05)
    assert r.power == pytest.approx(want, abs=1e-8)


def test_says_when_reliability_and_pilot_disagree():
    z = RNG(42).normal(size=(500, 2))
    x = op.Normal.from_pilot(np.c_[z, z.sum(1)])
    plan = dict(pairs={("X1", "Y1"): .4}, effect_scale="underlying")
    r = op.plan_correlation(x, op.Normal(), reliability=(.8, 1), **plan)
    assert "approximate" in str(r.estimate_power(50, simulations=5))
    r = op.plan_correlation(x, op.Normal(), reliability=(.999, 1), **plan)
    assert "approximate" not in str(r.estimate_power(50, simulations=5))


@pytest.mark.parametrize("mean, dispersion, fold", [
    (1_000_000, 1e-6, 1.0015), (60_000, 1e-6, 1.006), (100_000, .02, 1.2), (30_000, .009, 1.1)])
def test_count_formula_with_huge_means(mean, dispersion, fold):
    s = op.plan_comparison(op.Counts(mean, dispersion), fold_change=fold)
    assert s.estimate_power(10, simulations=5000).power == pytest.approx(
        s.estimate_power(10, method="formula").power, abs=.03)


@pytest.mark.parametrize("blank", [None, np.nan, pd.NA, pd.NaT, ""])
def test_missing_people_are_not_a_pair(blank):
    table = np.exp(RNG(0).normal(size=(10, 2)))
    with pytest.raises(ValueError, match="person has missing"):
        op.Metabolomics.from_pilot(table, groups=[0] * 5 + [1] * 5, person=[blank, 1, 2, 3, 4] * 2)
    with pytest.raises(ValueError, match="groups has missing"):
        op.Metabolomics.from_pilot(table, groups=[blank] * 5 + [1] * 5)


def test_warning_wording():
    def careless(x, y, pairs):
        return dict.fromkeys(pairs, .04)
    null = op.plan_correlation(op.Normal(features=3), op.Normal(features=3), pairs={}, test=careless)
    note = " ".join(null.estimate_power(15, simulations=400).notes)
    assert "of studies would report a false finding" in note
    layer = op.Counts(np.exp(RNG(0).normal(np.log(.4), 1, 300)), .3)
    mixed = op.plan_comparison(layer, fold_change=4, n_controls=5)
    note = " ".join(mixed.estimate_power(50, simulations=300).notes)
    assert "on average" in note and "false" in note
