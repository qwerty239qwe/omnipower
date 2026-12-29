"""Cases against controls."""

import warnings

import numpy as np
import pytest

import omnipower as op

compare = op.plan_comparison


def test_matches_r_power_t_test():
    r = compare(op.Normal(), cohens_d=.5).estimate_sample_size(method="formula")
    assert (r.n, r.n_controls, r.n_total) == (64, 64, 128)     # power.t.test: 63.77


@pytest.mark.parametrize("arms", [{}, {"ratio": 2}, {"n_controls": 30}])
@pytest.mark.parametrize("n", [20, 40])
def test_formula_agrees_with_simulation(arms, n):
    s = compare(op.LogNormal(cv=.6), fold_change=1.5, **arms)
    assert s.estimate_power(n, simulations=4000).power == pytest.approx(
        s.estimate_power(n, method="formula").power, abs=.03)


def test_bonferroni_formula():
    s = compare(op.Normal(features=20), cohens_d=1, changed_fraction=.1, correction="bonferroni")
    assert s.estimate_power(30, simulations=2000).power == pytest.approx(
        s.estimate_power(30, method="formula").power, abs=.03)


def test_complete_null():
    r = compare(op.LogNormal(cv=.6, features=200), fold_changes={}).estimate_power(
        10, simulations=1000)
    assert r.fwer < .05 + 2.6 * np.sqrt(.05 * .95 / 1000)
    assert np.isnan(r.power)


def test_named_features():
    s = compare(op.LogNormal(cv=.6, features=["IL6", "TNF", "CRP"]),
                fold_changes={"IL6": 3, "TNF": .3}, correction=None)
    r = s.estimate_power(15, simulations=500)
    assert r.at().n_targets == 2
    assert r.power > .9 and r.fdr < .06


def test_neighbours_of_a_changed_feature_do_not_change():
    rng = np.random.default_rng(0)
    table = rng.normal(size=(100, 1)) + .3 * rng.normal(size=(100, 6))
    s = compare(op.Normal.from_pilot(table), cohens_ds={"F1": 2}, correction="bonferroni")
    assert s.estimate_power(20, simulations=1000).fwer < .06


@pytest.mark.parametrize("effect, up", [(2, True), (.5, False)])
def test_direction(effect, up):
    seen = []

    def test(cases, controls):
        seen.append(np.median(cases["F1"]) > np.median(controls["F1"]))
        assert len(cases["F1"]) == 50 and len(controls["F1"]) == 100
        return {"F1": .01}
    r = compare(op.LogNormal(cv=.6), fold_change=effect, ratio=2, test=test).estimate_power(
        50, simulations=20)
    assert np.mean(seen) == up and r.power == 1 and r.test == "test"


def test_recruiting():
    s = compare(op.Normal(), cohens_d=.5, ratio=2, dropout=.2)
    r = s.estimate_power(20, method="formula")
    assert r.n_recruited == {"cases": 25, "controls": 50}
    r = compare(op.Normal(), cohens_d=.5, n_controls=90, dropout=.2).estimate_power(
        20, method="formula")
    assert r.n_recruited == {"cases": 25, "controls": 0}
    assert (r.n_controls, r.n_total) == (90, 110)
    assert "20 cases and 90 controls" in str(r) and "recruit 25 cases" in str(r)


def test_smallest_study():
    s = compare(op.Normal(), cohens_d=5, ratio=.25)
    assert s.estimate_sample_size(method="formula").tried[0].n == 6
    with pytest.raises(ValueError, match="at least 6"):
        s.estimate_power(5)


def test_too_few_fixed_controls():
    with pytest.raises(ValueError, match="additional controls"):
        compare(op.Normal(), cohens_d=.3, n_controls=10).estimate_sample_size(method="formula")


@pytest.mark.parametrize("layer, options, message", [
    (op.Normal(), dict(fold_change=2), "cohens_d"),
    (op.LogNormal(.6), dict(cohens_d=1), "fold_change"),
    (op.Counts(50, .2), dict(odds_ratio=2), "fold_change"),
    (op.LogNormal(.6), dict(fold_change=1), "no difference"),
    (op.LogNormal(.6), dict(fold_change=0), "above 0"),
    (op.LogNormal(.6), dict(fold_change=-2), "above 0"),
    (op.LogNormal(.6), dict(fold_change=float("nan")), "fold_change"),
    (op.Normal(), dict(cohens_d=0), "no difference"),
    (op.LogNormal(.6), dict(fold_change={"F1": 2}), "fold_changes"),
    (op.LogNormal(.6), dict(fold_changes=2), "dict"),
    (op.LogNormal(.6), dict(fold_changes={"IL6": 2}), "IL6"),
    (op.LogNormal(.6), dict(fold_change=2, fold_changes={}), "one"),
    (op.LogNormal(.6, 9), dict(fold_changes={}, changed_fraction=.1), "changed_fraction"),
    (op.LogNormal(.6, 9), dict(fold_change=2, changed_fraction=.01), "no changed"),
    (op.LogNormal(.6), dict(fold_change=2, ratio=0), "ratio"),
    (op.LogNormal(.6), dict(fold_change=2, ratio=2, n_controls=5), "not both"),
    (op.LogNormal(.6), dict(fold_change=2, n_controls=1), "n_controls"),
])
def test_bad_plans(layer, options, message):
    with pytest.raises(ValueError, match=message):
        compare(layer, **options)


def test_cutoffs_are_for_correlations():
    s = compare(op.Normal(), cohens_d=1)
    with pytest.raises(ValueError, match="cutoff"):
        s.estimate_power(20, cutoffs=[.5])
    with pytest.raises(ValueError, match="cutoff"):
        s.estimate_sample_size(cutoff=.5)


def test_custom_test_must_return_single_numbers():
    s = compare(op.Normal(features=2), cohens_d=1, changed_fraction=.5,
                test=lambda a, b: {k: [.01] for k in a})
    with pytest.raises(ValueError, match="one number per feature"):
        s.estimate_power(20, simulations=1)


@pytest.mark.parametrize("layer, name, down", [
    (op.Normal(), "cohens_d", lambda v: -v), (op.LogNormal(.6), "fold_change", lambda v: 1 / v),
    (op.Counts(200, .2), "fold_change", None), (op.Binary(.3), "odds_ratio", None)])
def test_detectable_effect(layer, name, down):
    s = compare(layer)
    up = s.estimate_detectable_effect(60, method="formula")
    low = s.estimate_detectable_effect(60, method="formula", direction="down")
    assert .8 <= up.power < .82 and .8 <= low.power < .82
    neutral = 0 if name == "cohens_d" else 1
    assert low.effect < neutral < up.effect
    if down:
        assert low.effect == pytest.approx(down(up.effect), rel=1e-6)
    assert compare(layer, **{name: up.effect}).estimate_power(
        60, simulations=3000).power == pytest.approx(up.power, abs=.03)


# Counts

@pytest.mark.parametrize("pilot", [False, True])
def test_counts_change_by_the_fold_change(pilot):
    layer = op.Counts(50, .2, features=2)
    if pilot:
        layer = op.Counts.from_pilot(np.random.default_rng(0).negative_binomial(5, .1, (40, 12)))
    seen = []
    compare(layer, fold_changes={"F1": 2}, test=lambda a, b: seen.append(
        [a["F1"].mean(), b["F1"].mean(), a["F2"].mean(), b["F2"].mean()]) or dict.fromkeys(a, 1)
        ).estimate_power(2000, simulations=5)
    m = np.mean(seen, 0)
    want = layer.mean[[0, 0, 1, 1]] * [2, 1, 1, 1]
    np.testing.assert_allclose(m, want, rtol=.03)


@pytest.mark.parametrize("mean", [5, 200])
def test_counts_null(mean):
    r = compare(op.Counts(mean, .3), fold_changes={}).estimate_power(10, simulations=4000)
    assert r.p_any_rejection == pytest.approx(.05, abs=.012)


def test_control_sets_the_baseline():
    rng = np.random.default_rng(0)
    table = np.vstack([rng.poisson(10, (500, 12)), rng.poisson(30, (500, 12))])
    groups = ["healthy"] * 500 + ["ill"] * 500
    layer = op.Counts.from_pilot(table, groups=groups, control="healthy", depth=np.ones(1000))
    np.testing.assert_allclose(layer.mean, 10, rtol=.05)
    assert layer.dispersion.max() < .02         # the group difference is not noise
    unclear = op.Counts.from_pilot(table, groups=groups)
    with pytest.raises(ValueError, match="control="):
        compare(unclear, fold_change=2)
    with pytest.raises(ValueError, match="sick"):
        op.Counts.from_pilot(table, groups=groups, control="sick")
    with pytest.raises(ValueError, match="groups"):
        op.Counts.from_pilot(table, control="healthy")


@pytest.mark.parametrize("mean, dispersion, fold, n, controls", [
    (10, .5, 2, 10, 10), (10, .5, 2, 10, 30), (20, .5, .5, 10, 10), (200, .15, 2, 5, 5),
    (200, .15, .5, 5, 15), (3, .3, 2, 20, 20), (200, 1.5, 3, 20, 20), (60_000, .3, 2, 10, 10)])
def test_counts_formula(mean, dispersion, fold, n, controls):
    s = compare(op.Counts(mean, dispersion), fold_change=fold, n_controls=controls)
    assert s.estimate_power(n, simulations=10_000).power == pytest.approx(
        s.estimate_power(n, method="formula").power, abs=.035)


@pytest.mark.parametrize("mean, dispersion, fold, n", [
    (2, .3, 3, 20), (5, .3, .5, 20), (50, 2, 2, 20), (50, .3, 2, 4)])
def test_counts_formula_knows_its_limits(mean, dispersion, fold, n):
    with pytest.raises(ValueError, match="simulation"):
        compare(op.Counts(mean, dispersion), fold_change=fold).estimate_power(n, method="formula")


def test_formula_says_when_it_could_not_look_lower():
    r = compare(op.Counts(200, .15), fold_change=4, n_controls=40).estimate_sample_size(
        method="formula")
    assert r.n == 5 and "fewer than 5" in " ".join(r.notes)


def test_genes_that_are_all_zero():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = compare(op.Counts(.05, [.2, .4] * 25), fold_change=2).estimate_power(
            3, simulations=50)
    assert r.fwer < .15
