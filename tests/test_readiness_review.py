"""Findings of the package readiness review of 26 December 2026."""

import json

import numpy as np
import pytest
from scipy.stats import norm, ttest_rel

import omnipower as op
from omnipower.population import products

RNG = np.random.default_rng


def cells(planned):
    """200 donors who do not differ at all: everything seen is noise of cells and counting."""
    y = RNG(8).negative_binomial(1, 1 / 101, (20_000, 1))
    return op.SingleCell.from_pilot(y, donor=np.repeat(np.arange(200), 100),
                                    depth=np.full(20_000, 10_000), cells=planned)


def test_pilot_cells_are_new_at_every_visit():
    study = op.plan_comparison(cells(8), fold_change=1.3, paired=True, within_person=.95)
    mu = np.array([130, 100])[:, None, None]
    a, b = np.log(RNG(2).negative_binomial(8, 1 / (1 + mu), (2, 20_000, 12)) + .5)
    real = (ttest_rel(a, b, axis=-1).pvalue < .05).mean()
    assert study.estimate_power(12, simulations=1500).power == pytest.approx(real, abs=.05)


def test_more_cells_make_visits_more_alike():
    layers = [cells(k) for k in (8, 100, 5000)]
    steady = [float(v.steady[0]) for v in layers]
    assert steady == sorted(steady) and steady[0] < .1 < .5 < steady[2]
    # Each redrawn pilot has its own share: more variance than noise explains is between donors.
    drawn = layers[1].redrawn(RNG(0))
    assert drawn.steady == pytest.approx(1 - drawn.extra / drawn.log_var)
    for arm in (False, True):
        design = op.plan_comparison(layers[1], fold_change=1.3, paired=True, control_arm=arm,
                                    within_person=.9).design
        assert design.within == pytest.approx(.9 * layers[1].steady)


def censored(flip=False):
    x = np.exp(.5 * norm.ppf((np.arange(1000) + .5) / 1000))
    v = np.r_[x, 3 * x][:, None]
    v[v < np.exp(.5 * norm.ppf(.4))] = np.nan
    names = np.repeat(["control", "case"], 1000)
    return (v[::-1], names[::-1]) if flip else (v, names)


@pytest.mark.parametrize("flip", [False, True])
def test_missing_share_is_that_of_controls(flip):
    v, names = censored(flip)
    layer = op.Proteomics.from_pilot(v, groups=names, control="control")
    assert layer.missing[0] == pytest.approx(.4)
    assert op.Proteomics.from_pilot(v, groups=names, control="case").missing[0] == pytest.approx(.007)
    power = op.plan_comparison(layer, fold_change=.5).estimate_power(12, simulations=1000).power
    assert power == pytest.approx(.745, abs=.04)


def test_a_censored_pilot_must_name_its_controls():
    v, names = censored()
    layer = op.Proteomics.from_pilot(v, groups=names)
    with pytest.raises(ValueError, match="control="):
        op.plan_comparison(layer, fold_change=.5)
    op.plan_correlation(layer, op.Normal(), rho=.4, effect_scale="underlying")
    whole = np.exp(RNG(0).normal(size=(20, 5)))
    a, b = (op.Proteomics.from_pilot(whole, groups=["a", "b"] * 10, **k) for k in ({}, {"control": "a"}))
    np.testing.assert_array_equal(a.cv, b.cv)
    assert op.plan_comparison(a, fold_changes={}) and not b.missing.any()


@pytest.mark.parametrize("maf, n", [(.001, 10), (.01, 30), (.3, 50)])
def test_no_finding_without_carriers(maf, n):
    study = op.plan_correlation(op.Genotype(maf), op.Normal(), betas={})
    got = study.estimate_power(n, method="formula").p_any_rejection
    same = (1 - maf)**(2 * n) + (2 * maf * (1 - maf))**n + maf**(2 * n)
    assert got == pytest.approx(.05 * (1 - same), rel=.001)


def test_a_few_tested_pairs_of_a_huge_panel():
    """All 1e9 pairs would take 9 GB."""
    x, y = op.Normal(features=100_000), op.Normal(features=10_000)
    study = op.plan_correlation(x, y, pairs={("X5", "Y7"): .6}, tested_pairs=[("X5", "Y7"), ("X9", "Y1")])
    truth = study.design.truth(None)
    assert truth[1].tolist() == [.6, 0] and truth[2].tolist() == [True, False]
    assert study.estimate_power(30, simulations=3).family_size == 2


def test_some_pairs_agree_with_all_pairs():
    r = RNG(0)
    a, b, i, j = r.normal(size=(4, 1200)), r.normal(size=(4, 1000)), r.integers(1200, size=50), r.integers(1000, size=50)
    np.testing.assert_allclose(products(a, b, i, j), (a.T @ b)[i, j])
    x, y = (op.Normal.from_pilot(r.normal(size=(60, 1)) + r.normal(size=(60, 6))) for _ in range(2))
    links = {("X1", "Y2"): .3, ("X4", "Y5"): .25, ("X4", "Y6"): .2}
    tested = [("X6", "Y5"), ("X4", "Y5"), ("X1", "Y1"), ("X2", "Y2")]     # any order; two links left out
    whole, some = (op.plan_correlation(x, y, pairs=links, **k).design.truth(None)
                   for k in ({}, {"tested_pairs": tested}))
    at = [(int(a[1]) - 1, int(b[1]) - 1) for a, b in tested]
    for all_of_them, few in zip(whole[1:], some[1:]):
        np.testing.assert_allclose(few, [all_of_them.reshape(6, 6)[k] for k in at], atol=1e-12)


def test_export_holds_the_plan_but_no_person():
    values = RNG(0).lognormal(size=(12, 3))
    layer = op.Proteomics.from_pilot(values, groups=["a", "b"] * 6)
    study = op.plan_comparison(layer, fold_changes={"F1": 3}, dropout=.1, ratio=2)
    result = study.estimate_sample_size(simulations=40, seed=3)
    out = json.loads(json.dumps(result.to_dict(replicates=True), allow_nan=False))
    assert out["seed"] == 3 and out["confirming"] and out["confirmed"] == result.confirmed
    assert out["n_controls"] == 2 * out["n"] and out["design"]["dropout"] == .1
    assert out["design"]["data"]["from_pilot"] and out["design"]["effects"] == {"F1": 3}
    scores = np.array(out["replicates"]["power None"])
    assert scores.mean() == pytest.approx(result.power) and len(scores) == 40
    assert out["power"][0]["standard_error"] == pytest.approx(scores.std(ddof=1) / 40**.5)
    text = json.dumps(result.to_dict())
    assert "replicates" not in text and not any(f"{v:.6f}" in text for v in values.ravel())
    pairs = op.plan_correlation(op.Genotype(.3), op.Normal(), betas={("X1", "Y1"): .5})
    for r in (pairs.estimate_power(30, method="formula"), pairs.estimate_power(30, simulations=5)):
        assert json.loads(json.dumps(r.to_dict(), allow_nan=False))["design"]["links"][0][:2] == ["X1", "Y1"]
