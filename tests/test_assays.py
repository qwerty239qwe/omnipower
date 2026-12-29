"""What instruments do to data: missing low values, absent microbes, shares of a total."""

import numpy as np
import pandas as pd
import pytest

import omnipower as op

RNG = np.random.default_rng
compare = op.plan_comparison


def seen_by_a_test(layer, n=50_000, **options):
    seen = {}

    def test(a, b):
        seen.update(a=np.column_stack(list(a.values())), b=np.column_stack(list(b.values())))
        return dict.fromkeys(a, 1)
    compare(layer, test=test, **options).estimate_power(n, simulations=1)
    return seen["a"], seen["b"]


# Missing low values

def test_low_values_go_missing():
    a, b = seen_by_a_test(op.Proteomics(.5, missing=.3), fold_change=2)
    assert np.isnan(b).mean() == pytest.approx(.3, abs=.01) and np.isnan(a).mean() < .05
    whole = op.Proteomics(.5).sample(RNG(0).normal(size=(50_000, 1)))
    assert np.nanmin(b) == pytest.approx(np.quantile(whole, .3), rel=.02)


def test_missing_values_cost_power():
    def power(missing, **o):
        return compare(op.Proteomics(.5, 20, missing=missing), fold_change=.6, **o).estimate_power(
            20, simulations=200).power
    assert power(0) > power(.5) + .1
    r = compare(op.Proteomics(.5, 40, missing=.4), fold_changes={}).estimate_power(
        15, simulations=600)
    assert r.fwer < .08


def test_half_of_the_lowest_value_is_filled_in():
    from omnipower.group_tests import t_test

    def half(a, b):
        both = np.r_[a["F1"], b["F1"]]
        both = np.log(np.where(np.isnan(both), np.nanmin(both) / 2, both))[:, None]
        return {"F1": t_test(both[:len(a["F1"])], both[len(a["F1"]):], False)[0]}
    layer = op.Metabolomics(.8, missing=.3)
    powers = [compare(layer, fold_change=2, test=t).estimate_power(15, simulations=300).power
              for t in (None, half)]
    assert powers[0] == powers[1]


def test_missing_in_correlations_and_formula():
    plan = op.plan_correlation(op.Proteomics(.5, missing=.4), op.Normal(), rho=.5,
                               effect_scale="underlying")
    full = op.plan_correlation(op.Proteomics(.5), op.Normal(), rho=.5)
    assert plan.estimate_power(40, simulations=1000).power < full.estimate_power(
        40, simulations=1000).power
    for study in (plan, compare(op.Proteomics(.5, missing=.1), fold_change=2)):
        with pytest.raises(ValueError, match="simulation"):
            study.estimate_power(20, method="formula")


@pytest.mark.parametrize("grouped", [False, True])
def test_pilot_with_missing_values(grouped):
    rng = RNG(0)
    groups = np.repeat([0, 1], 100)
    logs = 1 + .5 * rng.normal(size=(200, 30)) + (.4 * groups[:, None] if grouped else 0)
    logs[logs < 1 - .3] = np.nan
    layer = op.Proteomics.from_pilot(np.exp(logs), **(dict(groups=groups, control=0) if grouped else {}))
    np.testing.assert_allclose(np.sqrt(np.log1p(layer.cv**2)).mean(), .5, atol=.02)
    np.testing.assert_allclose(layer.missing, np.isnan(logs[:100 if grouped else 200]).mean(0))
    assert compare(layer, fold_change=2).estimate_power(20, simulations=20).power > .5


def test_pilot_messages():
    x = np.exp(RNG(0).normal(size=(10, 3)))
    x[:7, 1] = np.nan
    with pytest.raises(ValueError, match="half.*number 2"):
        op.Proteomics.from_pilot(x)
    x[:7, 1] = 0
    with pytest.raises(ValueError, match="NaN"):
        op.Proteomics.from_pilot(x)
    x[:7, 1] = 1.5
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="person"):
        op.Proteomics.from_pilot(x, groups=[0] * 5 + [1] * 5, person=[*range(5)] * 2)
    with pytest.raises(ValueError, match="missing"):
        op.Normal.from_pilot(x)
    with pytest.raises(ValueError, match="missing"):
        op.Proteomics(.5, missing=.95)


# Absent microbes

def test_absent_microbes():
    a, b = seen_by_a_test(op.Microbiome(1000, .5, absent=.4), fold_change=2)
    assert (b == 0).mean() == pytest.approx(.4, abs=.01)
    assert np.median(a[a > 0]) / np.median(b[b > 0]) == pytest.approx(2, abs=.05)
    a, b = seen_by_a_test(op.Microbiome(1000, .5, absent=.4), fold_changes={}, paired=True,
                          within_person=.5)
    np.testing.assert_array_equal(a == 0, b == 0)       # carriers stay carriers


def test_absence_costs_power():
    powers = [compare(op.Microbiome(1000, 1, absent=v), fold_change=4).estimate_power(
        20, simulations=400).power for v in (0, .4)]
    assert powers[0] > powers[1] + .3


# Shares of a fixed total

def test_a_bloom_makes_the_others_shrink():
    layer = op.Microbiome([5000, *[500] * 10], .5, compositional=True)
    a, b = seen_by_a_test(layer, fold_changes={"F1": 4}, n=20_000)
    assert a.sum() == pytest.approx(b.sum(), rel=.02)
    assert np.median(a[:, 1]) / np.median(b[:, 1]) == pytest.approx(10 / 25, abs=.06)
    a, b = seen_by_a_test(op.Microbiome([5000, *[500] * 10], .5), fold_changes={"F1": 4}, n=20_000)
    assert np.median(a[:, 1]) / np.median(b[:, 1]) == pytest.approx(1, abs=.03)


def test_false_findings_from_shares_are_reported():
    options = dict(fold_changes={"F1": 6})
    layer = [op.Microbiome([5000, *[500] * 10], .5, compositional=v) for v in (False, True)]
    fair, shares = (compare(v, **options).estimate_power(30, simulations=200) for v in layer)
    assert fair.fdr < .08 and shares.fdr > .5 and "on average" in " ".join(shares.notes)
    assert "proportions" in " ".join(shares.notes)


def test_compositional_pilot_and_messages():
    y = RNG(0).poisson(RNG(1).lognormal(4, 1, (40, 12)))
    layer = op.Microbiome.from_pilot(y, compositional=True)
    assert layer.compositional and layer.redrawn(RNG(0)).compositional
    with pytest.raises(ValueError, match="all microbes"):
        op.Microbiome(50, 1, compositional=True)
    with pytest.raises(ValueError, match="absent"):
        op.Microbiome(50, 1, absent=1)
    with pytest.raises(ValueError, match="plan_comparison"):
        op.plan_correlation(layer, op.Normal(), rho=.3)


def test_shares_come_from_the_pilot():
    """A microbe that is half of everyone's reads, except in a few who lack it: no log-normal."""
    rng = np.random.default_rng(1)
    y = rng.poisson(200 * np.exp(rng.normal(0, .5, (60, 30))))
    y[:, 0] = np.where(np.arange(60) < 9, 1, y[:, 1:].sum(1))
    layer = op.Microbiome.from_pilot(y, compositional=True)
    effect = np.ones(30)
    effect[0] = 10
    z = layer.normals(4000, rng)
    before, after = (layer.sample(z, np.random.default_rng(2), e) for e in (np.ones(30), effect))
    shift = after[:, 1:].sum(1) / before[:, 1:].sum(1)
    assert np.median(shift) == pytest.approx(1 / 5.5, rel=.1)
    assert (shift > .8).mean() == pytest.approx(.15, abs=.03)
