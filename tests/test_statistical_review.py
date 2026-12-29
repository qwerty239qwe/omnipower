"""Faults found by the review of 27 December 2026, each with its own check."""
import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import hypergeom, linregress, ttest_ind

import omnipower as op

RNG = np.random.default_rng
SET = {"S": [f"F{i + 1}" for i in range(20)]}


def normal_pilot(seed=33, people=20):
    return op.Normal.from_pilot(RNG(seed).normal(size=(people, 20)))


# 1. Repeated values other than zeros: see also test_spearman_p.py

@pytest.mark.parametrize("ones, others", [(5, 10), (5, 5), (12, 12), (3, 20)])
def test_yes_no_features_have_exact_p_values(ones, others):
    i, both = np.arange(25), np.arange(max(0, ones + others - 25), min(ones, others) + 1)
    rho, p = np.array([[v.item() for v in op.spearman_test(i < ones, (i >= ones - k) & (i < ones - k + others))]
                       for k in both]).T
    chance = hypergeom.pmf(both, 25, ones, others)
    exact = np.array([chance[np.abs(rho) >= abs(r) - 1e-9].sum() for r in rho])
    assert p[p < .1] == pytest.approx(exact[p < .1])
    assert chance[p <= .05].sum() <= .05


# 2. Names of people

@pytest.mark.parametrize("take", [lambda t: t, lambda t: t.iloc[:, 0]], ids=["table", "column"])
def test_people_in_another_order_are_refused(take):
    x = pd.DataFrame({"x": np.arange(25.)}, index=[f"P{i}" for i in range(25)])
    y = pd.DataFrame({"y": np.arange(25.)}, index=RNG(5).permutation(x.index))
    with pytest.raises(ValueError, match="different order"):
        op.spearman_test(take(x), take(y))
    assert op.spearman_test(take(x), take(y.loc[x.index]))[0].item() == pytest.approx(-.109, abs=.3)
    assert op.spearman_test(take(x), take(y).to_numpy())[0].item() == pytest.approx(1)
    twice = x.rename(index={"P1": "P0"})
    with pytest.raises(ValueError, match="more than once"):
        op.spearman_test(take(twice), take(twice))


# 3. Scores of a few variants: people carry whole copies

def test_a_score_of_one_variant_is_that_variant():
    score = op.plan_score(op.PolygenicScore(betas={"v": 2.4}, maf={"v": .06}))
    variant = op.plan_correlation(op.Genotype(.06), op.Normal(), beta=2.4)
    for method in ("formula", "simulation"):
        assert score.estimate_power(10, method=method).power == pytest.approx(
            variant.estimate_power(10, method=method).power, abs=.04)
    assert score.estimate_sample_size(method="formula").n == variant.estimate_sample_size(method="formula").n == 14


@pytest.mark.parametrize("betas, maf, n", [([1.2, -.8], [.05, .1], 30), ([.4] * 6, [.02, .05, .1, .3, .5, .8], 25)])
def test_traits_scored_by_a_few_variants(betas, maf, n):
    rng, betas, maf = RNG(0), np.array(betas), np.array(maf)
    names = [f"v{i}" for i in range(len(maf))]
    study = op.plan_score(op.PolygenicScore(betas=dict(zip(names, betas)), maf=dict(zip(names, maf))))
    left, found = math.sqrt(1 - (2 * maf * (1 - maf) * betas**2).sum()), []
    for _ in range(3000):
        x = rng.binomial(2, maf, (n, len(maf))) @ betas
        found.append(np.ptp(x) > 0 and linregress(x, x + left * rng.normal(size=n)).pvalue < .05)
    assert study.estimate_power(n, simulations=3000).power == pytest.approx(np.mean(found), abs=.04)
    assert study.estimate_power(n, method="formula").power == pytest.approx(np.mean(found), abs=.04)


@pytest.mark.parametrize("ratios, freq", [([3], [.06]), ([1 / 3], [.06]), ([.4] * 5, [.01] * 5),
                                          ([1.25, 1.15, .8], [.3, .45, .12])])
def test_diseases_scored_by_a_few_variants(ratios, freq):
    names, ratios, freq = [f"v{i}" for i in range(len(freq))], np.array(ratios), np.array(freq)
    study = op.plan_score(op.PolygenicScore(odds_ratios=dict(zip(names, ratios)), maf=dict(zip(names, freq))), ratio=2)
    n = study.estimate_sample_size(method="formula").n
    in_cases, rng, found = freq * ratios / (1 - freq + freq * ratios), RNG(1), []
    for _ in range(2000):
        a, b = (rng.binomial(2, f, (k, len(f))) @ np.log(ratios) for f, k in ((in_cases, n), (freq, 2 * n)))
        found.append(ttest_ind(a, b).pvalue < .05)
    assert np.mean(found) == pytest.approx(.8, abs=.04)
    assert study.estimate_power(n, simulations=2000).power == pytest.approx(np.mean(found), abs=.04)


# 4. Doubt from the pilot, for pairs

@pytest.mark.parametrize("control_arm", [False, True])
def test_doubt_about_a_set_reaches_pairs(control_arm):
    """The effect is in SDs of a gene, so only the spread of the score is in doubt."""
    study = op.plan_comparison(normal_pilot(), gene_sets=SET, changed_in_set=.5, cohens_d=.2, paired=True,
                               within_person=.5, control_arm=control_arm)
    low, high = study.estimate_power(20, simulations=200).power_range
    assert high - low > .15


def test_doubt_about_real_pairs():
    rng = RNG(3)
    person = rng.normal(size=(20, 20))
    table = np.concatenate([person + .7 * rng.normal(size=(20, 20)) for _ in range(2)])
    layer = op.Normal.from_pilot(table, np.repeat(["a", "b"], 20), person=np.tile(np.arange(20), 2))
    study = op.plan_comparison(layer, gene_sets=SET, changed_in_set=.5, cohens_d=.2, paired=True)
    low, high = study.estimate_power(20, simulations=200).power_range
    assert high - low > .1


def test_no_range_where_nothing_is_in_doubt():
    r = op.plan_comparison(normal_pilot(), cohens_d=.8, paired=True, within_person=.5).estimate_power(15, simulations=50)
    assert r.power_range is None and "SDs" in r.unavailable["power_range"]


# 5. The rest

@pytest.mark.parametrize("options", [dict(gene_sets=SET, changed_sets=[]), dict(cohens_ds={})])
def test_nothing_differs_in_a_plan_from_a_pilot(options):
    r = op.plan_comparison(normal_pilot(), **options).estimate_power(12, simulations=50)
    assert r.power_range is None and "no feature differs" in r.unavailable["power_range"]
    assert r.fdr is not None and r.p_any_rejection is not None and "nan" not in str(r)


def test_the_formula_knows_the_smallest_p_value():
    for rho in (1, .999):
        study = op.plan_correlation(op.Normal(), op.Normal(), rho=rho, alpha=5e-8)
        assert [study.estimate_power(n, method="formula").power for n in (10, 11)] == [0, 0]
    study = op.plan_correlation(op.Normal(), op.Normal(), rho=1, alpha=5e-8)
    assert study.estimate_sample_size(method="formula").n == 12
    assert study.estimate_power(12, simulations=20).power == 1


def test_the_record_says_which_genes_are_in_a_set():
    a, b = (json.loads(json.dumps(op.plan_comparison(
        normal_pilot(), gene_sets={"A": genes, "B": ["F3", "not measured"]}, cohens_d=.5, changed_sets=["A"],
        changed_in_set=1).estimate_power(12, simulations=5).to_dict()))["design"] for genes in (["F1"], SET["S"]))
    assert a["gene_sets"] == {"A": ["F1"], "B": ["F3"]} and len(b["gene_sets"]["A"]) == 20
    assert a["changed_sets"] == ["A"] and a["changed_in_set"] == 1
