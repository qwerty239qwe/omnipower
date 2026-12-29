"""Small pilots and real shapes: the errors that real cohorts and the second review exposed."""

import numpy as np
import pandas as pd
import pytest

import omnipower as op

compare = op.plan_comparison


def lognormal_table(rng, sd, n):
    return np.exp(rng.normal(size=(n, len(sd))) * sd)


@pytest.mark.parametrize("people", [6, 20])
@pytest.mark.parametrize("kind", ["LogNormal", "Normal", "Counts"])
def test_small_pilot_does_not_flatter(kind, people):
    """Used as the truth, a 6-person pilot's spreads gave three times the real power."""
    sd = np.exp(np.random.default_rng(0).normal(np.log(.5), .4, 600))
    plan = dict(cohens_d=1.8) if kind == "Normal" else dict(fold_change=2.5)
    truth, pilots = [], []
    if kind == "Normal":        # the same effect for every feature is in SDs, so all are equal
        known = op.Normal(sd=sd)
    elif kind == "LogNormal":
        known = op.LogNormal(np.sqrt(np.expm1(sd**2)))
    for b in range(6):
        rng = np.random.default_rng([1, b])
        table = lognormal_table(rng, sd, people)
        if kind == "Counts":
            big = lognormal_table(rng, sd, 600)
            truth.append(op.Counts.from_pilot(np.round(big * 1000), depth=np.ones(600)))
            layer = op.Counts.from_pilot(np.round(table * 1000), depth=np.ones(people))
        else:
            truth.append(known)
            layer = getattr(op, kind).from_pilot(np.log(table) if kind == "Normal" else table)
        pilots.append(layer)

    def power(layers):
        return np.mean([compare(v, **plan).estimate_power(6, simulations=40, seed=i).power
                        for i, v in enumerate(layers)])
    assert power(pilots) == pytest.approx(power(truth), abs=.06)


def test_counts_pilot_keeps_the_log_spread_and_invents_no_zeros():
    """Microbes vary log-normally; a gamma of the same variance doubled the plan."""
    rng = np.random.default_rng(0)
    table = rng.poisson(np.exp(rng.normal(np.log(3000), 1.4, (400, 12))))
    layer = op.Counts.from_pilot(table, depth=np.ones(400))
    drawn = layer.sample(rng.standard_normal((20_000, 12)), rng)
    np.testing.assert_allclose(np.log(drawn + .5).std(0), np.log(table + .5).std(0), rtol=.05)
    assert (drawn == 0).mean() < .001


@pytest.mark.parametrize("mean", [3, 30])
def test_counts_pilot_separates_counting_noise(mean):
    rng = np.random.default_rng(0)
    table = rng.poisson(np.exp(rng.normal(np.log(mean), .7, (500, 12))))
    layer = op.Counts.from_pilot(table, depth=np.ones(500))
    drawn = layer.sample(rng.standard_normal((20_000, 12)), rng)
    np.testing.assert_allclose(np.log(drawn + .5).std(0).mean(), np.log(table + .5).std(0).mean(),
                               rtol=.06)


def test_no_formula_from_a_pilot_spread():
    layer = op.LogNormal.from_pilot(lognormal_table(np.random.default_rng(0), np.ones(1), 20))
    with pytest.raises(ValueError, match="simulation"):
        compare(layer, fold_change=2).estimate_power(20, method="formula")


def test_nearly_equal_spreads_do_not_switch_the_test():
    cv = np.full(200, .6)
    a, b = (compare(op.LogNormal(v), fold_change=2.5, changed_fraction=.1).estimate_power(
        5, simulations=100) for v in (cv, np.r_[cv[1:], .601]))
    assert a.test == b.test == "t-test"
    assert abs(a.power - b.power) < .02


@pytest.mark.parametrize("p, options, n", [
    (.3, dict(odds_ratio=1.45), 533), (.2, dict(odds_ratio=1.62, ratio=2), 283),
    (.48, dict(odds_ratio=.1, n_controls=11), 34)])
def test_fisher_search_finds_the_smallest(p, options, n):
    assert compare(op.Binary(p), **options).estimate_sample_size(method="formula").n == n


def test_fisher_search_near_max_n():
    s = compare(op.Binary(.9), odds_ratio=20, n_controls=20)
    assert s.estimate_sample_size(.5, method="formula", max_n=120).n == 68
    with pytest.raises(ValueError, match="additional controls"):
        compare(op.Binary(.3), odds_ratio=3, n_controls=10).estimate_sample_size(method="formula")


def test_warns_when_false_findings_exceed_alpha():
    layer = op.Counts(np.exp(np.random.default_rng(0).normal(np.log(.4), 1, 300)), .3)
    s = compare(layer, fold_change=4, n_controls=5)
    assert "false" in " ".join(s.estimate_power(50, simulations=300).notes)
    fine = compare(op.LogNormal(.5, features=50), fold_change=2)
    assert "false" not in " ".join(fine.estimate_power(20, simulations=100).notes)


@pytest.mark.parametrize("call, message", [
    (lambda: compare(pd.DataFrame({"a": [1, 2]}), fold_change=2), "from_pilot"),
    (lambda: compare(op.LogNormal(.6, 9), fold_change=2, changed_fraction="a"), "changed_fraction"),
    (lambda: compare(op.LogNormal(.6), fold_change=2, dropout="x"), "dropout"),
    (lambda: compare(op.Normal()).estimate_power(20), "cohens_d"),
    (lambda: compare(op.LogNormal(.6), fold_changes={}).estimate_sample_size(), "difference"),
    (lambda: compare(op.Counts(3.5, .3)).estimate_detectable_effect(
        60, direction="down", method="formula"), "simulation"),
    (lambda: op.Binary.from_pilot([[0], [1]] * 3, groups=list("aaabbb"), control="c"),
     "'a', 'b'"),
])
def test_messages(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_labels_that_became_floats():
    table = np.array([[0], [1], [1], [1], [0], [0]])
    layer = op.Binary.from_pilot(table, groups=[0., 0., 0., 1., 1., 1.], control=0)
    assert layer.p[0] == pytest.approx(2 / 3)


def test_count_formula_note_names_the_right_group():
    r = compare(op.Counts(50, .1), fold_change=8, ratio=.25).estimate_sample_size(method="formula")
    assert "fewer than 5" in " ".join(r.notes)
