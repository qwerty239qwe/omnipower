"""The same people measured twice, or matched pairs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import omnipower as op
from omnipower.group_tests import paired_t_test

compare = op.plan_comparison


def test_matches_r():
    t = np.loadtxt(Path(__file__).parents[1] / "reference/moderated_paired.csv", delimiter=",",
                   skiprows=1).T
    for column, moderate in ((10, False), (11, True)):
        np.testing.assert_allclose(paired_t_test(t[:5], t[5:10], moderate), t[column], rtol=1e-6)


def test_sample_size_matches_r():
    r = compare(op.Normal(), cohens_d=.5, paired=True, within_person=.6).estimate_sample_size(
        method="formula")
    assert (r.n, r.n_total, r.n_recruited) == (28, 28, 28)      # power.t.test: 27.08
    assert "28 pairs" in str(r) and "controls" not in str(r)


@pytest.mark.parametrize("layer, options", [
    (op.LogNormal(.6), dict(fold_change=1.4)), (op.Normal(), dict(cohens_d=-.6))])
@pytest.mark.parametrize("within", [0, .7])
def test_formula_agrees_with_simulation(layer, options, within):
    s = compare(layer, paired=True, within_person=within, **options)
    assert s.estimate_power(20, simulations=4000).power == pytest.approx(
        s.estimate_power(20, method="formula").power, abs=.03)


@pytest.mark.parametrize("layer", [
    op.LogNormal(.6), op.RNASeq(500, .3), op.Microbiome(5000, 1.4)])
def test_people_resemble_themselves(layer):
    kept = []

    def test(after, before):
        kept.append((after["F1"], before["F1"]))
        return {"F1": 1}
    compare(layer, fold_change=2, paired=True, within_person=.7, test=test).estimate_power(
        20_000, simulations=1)
    a, b = np.log(np.array(kept[0]) + (0.5 if layer.counts else 0))
    assert np.corrcoef(a, b)[0, 1] == pytest.approx(.7, abs=.03)
    assert a.mean() - b.mean() == pytest.approx(np.log(2), abs=.03)
    assert a.std() == pytest.approx(b.std(), rel=.03)


def test_null():
    s = compare(op.RNASeq(50, [.1, .4] * 30), fold_changes={}, paired=True, within_person=.5)
    assert s.estimate_power(8, simulations=600).fwer < .08


def pilot(rng, people, features=30, between=.8, within=.5, shift=1.0, scale=1.0):
    """Log-normal people measured twice, in shuffled order."""
    person = rng.normal(size=(people, features)) * between
    visits = [person + rng.normal(size=person.shape) * within for _ in range(2)]
    table = pd.DataFrame(scale * np.exp(np.vstack([visits[0], visits[1] + shift])))
    info = pd.DataFrame({"visit": ["before"] * people + ["after"] * people,
                         "who": [f"P{i}" for i in range(people)] * 2})
    order = rng.permutation(2 * people)
    return table.iloc[order], info.iloc[order]


@pytest.mark.parametrize("kind", ["Metabolomics", "Microbiome", "Normal"])
def test_pilot_learns_how_people_resemble_themselves(kind):
    table, info = pilot(np.random.default_rng(0), 400, scale=1000)
    options = {}
    if kind == "Microbiome":
        table, options = table.round(), dict(control="before", depth=np.ones(800))
    if kind == "Normal":
        table = np.log(table)
    layer = getattr(op, kind).from_pilot(table, groups=info.visit, person=info.who, **options)
    want = .8**2 / (.8**2 + .5**2)
    np.testing.assert_allclose(np.mean(layer.within), want, atol=.02)
    if kind == "Microbiome":        # the starting level, not the average of both visits
        assert np.median(layer.mean) == pytest.approx(1000 * np.exp((.64 + .25) / 2), rel=.1)


def test_small_paired_pilot_does_not_flatter():
    known = op.Metabolomics(np.sqrt(np.expm1(.8**2 + .5**2)), 300)
    truth = compare(known, fold_change=2, paired=True, within_person=.64 / .89,
                    test=lambda a, b: dict(zip(a, paired_t_test(
                        *(np.log(np.column_stack(list(v.values()))) for v in (a, b)), True))))
    got = []
    for b in range(6):
        table, info = pilot(np.random.default_rng([1, b]), 6, 300)
        layer = op.Metabolomics.from_pilot(table, groups=info.visit, person=info.who)
        got.append(compare(layer, fold_change=2, paired=True).estimate_power(
            10, simulations=60, seed=b).power)
    assert np.mean(got) == pytest.approx(truth.estimate_power(10, simulations=200).power, abs=.1)


TABLE, INFO = pilot(np.random.default_rng(0), 10)
PAIRED = op.Metabolomics.from_pilot(TABLE, groups=INFO.visit, person=INFO.who)


def person_pilot(who, groups=INFO.visit):
    return op.Metabolomics.from_pilot(TABLE, groups=groups, person=who)


@pytest.mark.parametrize("call, message", [
    (lambda: compare(op.Normal(), cohens_d=1, paired=True), "within_person"),
    (lambda: compare(op.Normal(), cohens_d=1, within_person=.5), "paired=True"),
    (lambda: compare(op.Normal(), cohens_d=1, paired=True, within_person=1), "below 1"),
    (lambda: compare(op.Normal(), cohens_d=1, paired=True, within_person=-.1), "at least 0"),
    (lambda: compare(op.Normal(), cohens_d=1, paired=True, within_person=.5, ratio=2), "ratio"),
    (lambda: compare(op.Normal(), cohens_d=1, paired=True, within_person=.5, n_controls=9),
     "n_controls"),
    (lambda: compare(op.Binary(.3), odds_ratio=2, paired=True, within_person=.5), "Binary"),
    (lambda: compare(PAIRED, fold_change=2), "paired=True"),
    (lambda: compare(PAIRED, fold_change=2, paired=True, within_person=.5), "pilot"),
    (lambda: op.plan_correlation(PAIRED, op.Normal(), rho=.5), "person"),
    (lambda: person_pilot(INFO.who, None), "groups"),
    (lambda: person_pilot(INFO.who.where(INFO.who != "P3", "P4")), "P4"),
    (lambda: person_pilot(INFO.who.iloc[::-1]), "same order"),
    (lambda: compare(op.RNASeq(50, .2), fold_change=2, paired=True, within_person=.5
                     ).estimate_power(20, method="formula"), "simulation"),
])
def test_messages(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_dropout_loses_whole_pairs():
    r = compare(op.Normal(), cohens_d=1, paired=True, within_person=.5, dropout=.2
                ).estimate_power(20, method="formula")
    assert r.n_recruited == 25 and "recruit 25" in str(r)
