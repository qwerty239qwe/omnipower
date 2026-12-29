"""Pathway analysis: one score per person and gene set, compared between groups."""

import json

import numpy as np
import pandas as pd
import pytest
import scipy.stats

import omnipower as op

GENES = [f"G{i}" for i in range(400)]
SETS = {f"S{k}": GENES[10 * k:10 * k + 20] for k in range(39)}      # each shares 10 genes with the next


def people(n, rng, change=None, sd=.5):
    """Log-normal amounts of genes that move together: neighbours share a hidden factor."""
    shared = rng.normal(size=(n, 20)).repeat(20, 1)
    logs = sd * (np.sqrt(.3) * shared + np.sqrt(.7) * rng.normal(size=(n, 400)))
    if change is not None:
        logs = logs + change
    return pd.DataFrame(np.exp(logs), columns=GENES)


def pilot(n=100, seed=0, **options):
    return op.LogNormal.from_pilot(people(n, np.random.default_rng(seed), **options))


def by_hand(a, b):
    """Mean z of a set's genes per person, then a t-test; BH over sets."""
    z = scipy.stats.zscore(np.log(np.vstack([a, b])), ddof=1)
    score = np.column_stack([z[:, 10 * k:10 * k + 20].mean(1) for k in range(39)])
    p = scipy.stats.ttest_ind(score[:len(a)], score[len(a):]).pvalue
    return scipy.stats.false_discovery_control(p) < .05


def test_power_matches_studies_of_the_same_population():
    rng, found = np.random.default_rng(1), []
    for _ in range(300):
        change = np.zeros(400)
        change[rng.choice(20, 10, replace=False)] = np.log(1.4)
        found.append(by_hand(people(25, rng, change), people(25, rng))[0])
    plan = op.plan_comparison(pilot(400), gene_sets=SETS, changed_sets=["S0"], fold_change=1.4, changed_in_set=.5)
    r = plan.estimate_power(25, simulations=400)
    assert r.power == pytest.approx(np.mean(found), abs=.08)
    assert (r.family_size, r.by_cutoff[None].n_targets) == (39, 1)
    assert "changed gene set(s)" in str(r) and "50% of the genes" in str(r)


def test_nothing_differs():
    r = op.plan_comparison(pilot(), gene_sets=SETS, changed_sets=[]).estimate_power(15, simulations=400)
    assert r.p_any_rejection < .09


def test_sets_that_share_changed_genes_are_not_false():
    study = op.plan_comparison(pilot(), gene_sets=SETS, changed_sets=["S5"], fold_change=2, changed_in_set=1)
    rngs = [np.random.default_rng(i) for i in range(3)]
    _, _, null, _, chosen = study.design.draw(10, *rngs)
    assert np.flatnonzero(chosen).tolist() == [5]
    assert np.flatnonzero(~null).tolist() == [4, 5, 6]


def test_unnamed_sets_are_drawn_at_random():
    design = op.plan_comparison(pilot(), gene_sets=SETS, fold_change=2, changed_fraction=.1).design
    picks = {tuple(np.flatnonzero(design.draw(4, *[np.random.default_rng([i, s]) for i in range(3)])[4])) for s in range(5)}
    assert len(picks) == 5 and all(len(p) == 4 for p in picks)


def test_spreads_are_redrawn_together():
    """In every direction, such as the score of a set, the variance is as unsure as df people leave it."""
    layer, rng = pilot(16), np.random.default_rng(0)
    member = np.zeros(400)
    member[:20] = 1 / 20 / np.sqrt(layer.pilot[0][:20])
    ratio, genes = [], []
    for _ in range(600):
        new = layer.redrawn_together(rng)
        f, shrink = new.factor
        assert shrink == 0 and np.allclose((f**2).sum(0), 1)
        own = np.sqrt(np.log1p(new.cv**2))
        ratio.append(((f * own @ member)**2).sum())
        genes.append(own[0]**2)
    moderated = np.sqrt((layer.pilot[2] * layer.pilot[3] + 15 * layer.pilot[0]) / (layer.pilot[2] + 15)) \
        if np.isfinite(layer.pilot[2]) else np.full(400, np.sqrt(layer.pilot[3]))
    centre = ((layer.residuals * moderated @ member)**2).sum()
    assert scipy.stats.kstest(15 * centre / np.array(ratio), "chi2", (15,)).pvalue > .001
    assert scipy.stats.kstest(15 * moderated[0]**2 / np.array(genes), "chi2", (15,)).pvalue > .001


def test_small_pilots_leave_more_doubt():
    def width(n):
        study = op.plan_comparison(pilot(n), gene_sets=SETS, changed_sets=["S0", "S9"], fold_change=1.4)
        low, high = study.estimate_power(25, simulations=200).power_range
        return high - low
    assert width(12) > 1.5 * width(150)


def test_other_questions_and_kinds_of_data():
    study = op.plan_comparison(pilot(), gene_sets=SETS, changed_sets=["S0"], fold_change=1.5)
    r = study.estimate_sample_size(simulations=100)
    assert 45 < r.n < 95 and r.n_range[0] <= r.n     # 60 by hand for a known spread
    json.dumps(r.to_dict())
    assert r.to_dict()["design"]["changed_sets"] == ["S0"]
    found = op.plan_comparison(pilot(), gene_sets=SETS, changed_sets=["S0"]).estimate_detectable_effect(r.n, simulations=100)
    assert found.effect == pytest.approx(1.5, abs=.12)

    logs = np.log(people(60, np.random.default_rng(0)))
    r = op.plan_comparison(op.Normal.from_pilot(logs), gene_sets=SETS, changed_sets=["S0"], cohens_d=.8).estimate_power(20, simulations=100)
    assert r.power_range[0] < r.power < r.power_range[1]
    counts = pd.DataFrame(np.random.default_rng(0).poisson(50 * people(40, np.random.default_rng(1))), columns=GENES)
    assert op.plan_comparison(op.RNASeq.from_pilot(counts), gene_sets=SETS, fold_change=2).estimate_power(20, simulations=50).power > .8
    pairs = op.plan_comparison(pilot(), gene_sets=SETS, changed_sets=["S0"], fold_change=1.4, paired=True, within_person=.7)
    apart = op.plan_comparison(pilot(), gene_sets=SETS, changed_sets=["S0"], fold_change=1.4)
    assert pairs.estimate_power(15, simulations=200).power > apart.estimate_power(15, simulations=200).power + .1
    arms = op.plan_comparison(pilot(), gene_sets=SETS, changed_sets=["S0"], fold_change=2, paired=True, within_person=.7, control_arm=True)
    assert arms.estimate_power(15, simulations=50).power > .5


def test_your_own_test_answers_per_set():
    seen = {}

    def smallest(cases, controls):
        seen["genes"] = len(cases)
        return {name: min(1, len(genes) * min(scipy.stats.ttest_ind(cases[g], controls[g]).pvalue for g in genes))
                for name, genes in few.items()}
    few = {k: SETS[k] for k in ("S0", "S9")}
    r = op.plan_comparison(pilot(), gene_sets=few, changed_sets=["S0"], fold_change=3, test=smallest).estimate_power(15, simulations=20)
    assert r.power > .8 and seen["genes"] == 400
    with pytest.raises(ValueError, match="gene set"):
        op.plan_comparison(pilot(), gene_sets=few, changed_sets=["S0"], fold_change=3,
                           test=lambda a, b: dict.fromkeys(a, .5)).estimate_power(15, simulations=2)


def test_genes_you_did_not_measure():
    sets = SETS | {"half": GENES[:10] + [f"other{i}" for i in range(10)], "none": ["other1"]}
    study = op.plan_comparison(pilot(), gene_sets=sets, changed_sets=["half"], fold_change=2)
    r = study.estimate_power(10, simulations=20)
    assert r.family_size == 40 and "1 gene set(s) excluded" in str(r)
    with pytest.raises(ValueError, match="none.*measured"):
        op.plan_comparison(pilot(), gene_sets=sets, changed_sets=["none"], fold_change=2)
    with pytest.raises(ValueError, match="same type of ID"):
        op.plan_comparison(pilot(), gene_sets={"a": ["ENSG1", "ENSG2"]}, fold_change=2)


@pytest.mark.parametrize("options, message", [
    (dict(gene_sets=SETS, fold_changes={"G1": 2}), "changed_sets"),
    (dict(changed_sets=["S0"], fold_change=2), "gene_sets"),
    (dict(changed_in_set=.5, fold_change=2), "gene_sets"),
    (dict(gene_sets=SETS, changed_sets=["S0"], changed_fraction=.1, fold_change=2), "changed_fraction"),
    (dict(gene_sets=SETS, changed_sets=["S99"], fold_change=2), "S99"),
    (dict(gene_sets=SETS, changed_sets="S0", fold_change=2), "list"),
    (dict(gene_sets=SETS, changed_sets=["S0", "S0"], fold_change=2), "twice"),
    (dict(gene_sets=SETS, changed_in_set=0, fold_change=2), "changed_in_set"),
    (dict(gene_sets=[GENES], fold_change=2), "dict"),
    (dict(gene_sets={"a": "G1"}, fold_change=2), "list"),
    (dict(gene_sets={}, fold_change=2), "empty"),
])
def test_wrong_arguments(options, message):
    with pytest.raises(ValueError, match=message):
        op.plan_comparison(pilot(20), **options)


def test_needs_a_pilot_of_amounts():
    with pytest.raises(ValueError, match="pilot"):
        op.plan_comparison(op.LogNormal(.5, features=GENES), gene_sets=SETS, fold_change=2)
    with pytest.raises(ValueError, match="Binary"):
        op.plan_comparison(op.Binary(.2, features=GENES), gene_sets=SETS, odds_ratio=2)
    with pytest.raises(ValueError, match="simulation"):
        op.plan_comparison(pilot(20), gene_sets=SETS, fold_change=2).estimate_power(20, method="formula")
