"""Polygenic scores: what they should explain, and how many people it takes to show it."""
import json
import math

import numpy as np
import pytest
from scipy.stats import norm, ttest_ind

import omnipower as op

RNG = np.random.default_rng


def r2_of(score, trait):
    return np.corrcoef(score, trait)[0, 1]**2


def test_r2_from_a_gwas_of_a_trait():
    """A GWAS of independent variants, reduced to the noise in its estimates."""
    rng, h2, m, n = RNG(0), .4, 5_000, 8_000
    found = []
    for _ in range(40):
        true = rng.normal(0, math.sqrt(h2 / m), m)
        weights = true + rng.normal(0, 1 / math.sqrt(n), m)
        found.append((true @ weights)**2 / (weights @ weights))
    score = op.PolygenicScore(heritability=h2, gwas_n=n, variants=m)
    assert score.r2 == pytest.approx(np.mean(found), rel=.02)


def test_r2_and_group_difference_from_a_gwas_of_a_disease():
    """People with 200 variants, of whom 5% are ill; as many healthy ones are sampled."""
    h2, m, k = .5, 200, .05
    r2, gap = [], []
    for seed in range(12):
        rng = RNG(seed)
        true = rng.normal(0, math.sqrt(h2 / m), m)
        true *= math.sqrt(h2 / (true @ true))

        def people(n):
            x = rng.standard_normal((n, m), dtype=np.float32)
            liability = x @ true + rng.normal(0, math.sqrt(1 - h2), n)
            return x, liability, liability > norm.isf(k)

        x, _, ill = people(16_000)
        cases = np.flatnonzero(ill)
        controls = np.flatnonzero(~ill)[:len(cases)]
        weights = x[cases].mean(0) - x[controls].mean(0)
        x, liability, ill = people(16_000)
        values = x @ weights
        r2.append(r2_of(values, liability))
        a, b = values[ill], values[~ill]
        gap.append((a.mean() - b.mean()) / math.sqrt((a.var() + b.var()) / 2))
    score = op.PolygenicScore(heritability=h2, gwas_n=(800, 800), prevalence=k, variants=m)
    assert score.r2 == pytest.approx(np.mean(r2), rel=.05)
    assert score.cohens_d == pytest.approx(np.mean(gap), rel=.05)


def test_a_published_score():
    """Schizophrenia, PGC 2022: heritability 0.24, 53,386 cases, 77,258 controls. It explained 7.3%."""
    score = op.PolygenicScore(heritability=.24, gwas_n=(53_386, 77_258), prevalence=.01)
    assert score.r2 == pytest.approx(.115, abs=.001)
    assert "at most" in op.plan_score(score).estimate_power(50, method="formula").notes[0]
    # An r2 of 7.3% should separate patients about as well as was found: AUC 0.72.
    found = op.PolygenicScore(r2=.073, prevalence=.01)
    assert norm.cdf(found.cohens_d / math.sqrt(2)) == pytest.approx(.72, abs=.03)


@pytest.mark.parametrize("r2, n", [(.3, 20), (.05, 150)])
def test_trait_power_is_that_of_a_regression(r2, n):
    study = op.plan_score(op.PolygenicScore(r2=r2))
    rng = RNG(1)
    x = rng.standard_normal((20_000, n))
    y = math.sqrt(r2) * x + math.sqrt(1 - r2) * rng.standard_normal(x.shape)
    x, y = (v - v.mean(1, keepdims=True) for v in (x, y))
    r = (x * y).sum(1) / np.sqrt((x**2).sum(1) * (y**2).sum(1))
    from scipy.stats import t
    found = (2 * t.sf(np.abs(r) * np.sqrt((n - 2) / (1 - r**2)), n - 2) < .05).mean()
    assert study.estimate_power(n, method="formula").power == pytest.approx(found, abs=.01)
    assert study.estimate_power(n, simulations=4000).power == pytest.approx(found, abs=.025)


def test_odds_ratio_per_sd():
    study = op.plan_score(op.PolygenicScore(odds_ratio=1.5), ratio=2)
    n = study.estimate_sample_size(method="formula").n
    rng, found = RNG(2), []
    x = rng.standard_normal(4_000_000)      # logistic: the odds rise 1.5-fold per SD
    ill = rng.random(len(x)) < 1 / (1 + np.exp(4 - math.log(1.5) * x))
    cases, controls = x[ill], x[~ill]
    for _ in range(3000):
        found.append(ttest_ind(rng.choice(cases, n), rng.choice(controls, 2 * n)).pvalue < .05)
    assert np.mean(found) == pytest.approx(.8, abs=.03)


def test_effects_per_variant():
    maf, ratios = {"rs1": .3, "rs2": .1}, {"rs1": 1.2, "rs2": .7}
    score = op.PolygenicScore(odds_ratios=ratios, maf=maf)
    want = math.sqrt(.42 * math.log(1.2)**2 + .18 * math.log(.7)**2)
    rng, f = RNG(0), np.array([.3, .1])     # per copy, cases have the allele more or less often
    g = f * [1.2, .7] / (1 - f + f * [1.2, .7])
    cases, controls = (rng.binomial(2, p, (2_000_000, 2)) @ np.log([1.2, .7]) for p in (g, f))
    found = (cases.mean() - controls.mean()) / math.sqrt((cases.var() + controls.var()) / 2)
    assert score.cohens_d == pytest.approx(found, abs=.004) == pytest.approx(want, rel=.05)
    assert op.PolygenicScore(odds_ratio=math.exp(want)).cohens_d == pytest.approx(want)
    assert op.PolygenicScore(betas={"rs1": .2}, maf={"rs1": .3}).r2 == pytest.approx(.42 * .04)
    assert op.PolygenicScore(betas={"rs1": .2}, maf={"rs1": .7}).r2 == pytest.approx(.42 * .04)
    corrected = op.shrink_effects(odds_ratios=ratios, p_values={"rs1": 1e-9, "rs2": 4e-8}, cutoff=5e-8)
    assert op.PolygenicScore(odds_ratios=corrected, maf=maf).cohens_d < want


def test_gwas_size_leads_back():
    trait = op.PolygenicScore(heritability=.3)
    n = trait.estimate_gwas_size(r2=.1)
    assert n == 100_000
    assert op.PolygenicScore(heritability=.3, gwas_n=n).r2 == pytest.approx(.1, rel=1e-4)
    ill = dict(heritability=.24, prevalence=.01, portability=.5)
    cases, controls = op.PolygenicScore(**ill).estimate_gwas_size(r2=.05, case_share=.25)
    assert controls == pytest.approx(3 * cases, abs=3)
    assert op.PolygenicScore(**ill, gwas_n=(cases, controls)).r2 == pytest.approx(.05, rel=1e-3)


def test_portability():
    assert op.PolygenicScore(r2=.1, portability=.4).r2 == pytest.approx(.04)
    half = op.PolygenicScore(odds_ratio=1.5, portability=.25)
    assert half.cohens_d == pytest.approx(math.log(1.5) / 2)
    few = dict(odds_ratios={"rs1": 1.3, "rs2": .8}, maf={"rs1": .3, "rs2": .1})
    assert op.PolygenicScore(**few, portability=.25).cohens_d == pytest.approx(
        op.PolygenicScore(**few).cohens_d / 2, rel=.03)


def test_many_variants_add_up_to_a_normal_score():
    maf = {f"rs{i}": f for i, f in enumerate(RNG(0).uniform(.05, .95, 400))}
    score = op.PolygenicScore(betas=dict.fromkeys(maf, .025), maf=maf)
    for method, room in (("formula", .002), ("simulation", .04)):
        few, many = (op.plan_score(v).estimate_power(60, method=method).power
                     for v in (score, op.PolygenicScore(r2=score.r2)))
        assert few == pytest.approx(many, abs=room)


def test_record():
    study = op.plan_score(op.PolygenicScore(heritability=.24, gwas_n=(5000, 9000), prevalence=.01))
    record = study.estimate_power(100, method="formula").to_dict()
    json.dumps(record)
    assert record["design"]["data"]["gwas_n"] == [5000, 9000]


@pytest.mark.parametrize("options, message", [
    ({}, "give one of"),
    (dict(r2=.1, odds_ratio=2), "give one of"),
    (dict(r2=0), "r2 must be"),
    (dict(r2=10), "r2 must be"),
    (dict(heritability=1.2), "heritability must be"),
    (dict(heritability=.3, gwas_n=0), "gwas_n"),
    (dict(heritability=.3, gwas_n=(500, 500)), "prevalence"),
    (dict(heritability=.3, gwas_n=1000, prevalence=.1), "cases, controls"),
    (dict(r2=.1, gwas_n=1000), "gwas_n applies only to heritability"),
    (dict(odds_ratio=1), "odds_ratio"),
    (dict(odds_ratio=-2), "odds_ratio"),
    (dict(odds_ratio=2, prevalence=.1), "prevalence"),
    (dict(odds_ratios={"rs1": 1.2}), "maf"),
    (dict(odds_ratios={"rs1": 1.2}, maf={"rs2": .1}), "same variants"),
    (dict(odds_ratios={"rs1": 1.2}, maf={"rs1": 1}), "maf must be"),
    (dict(odds_ratios={}, maf={}), "at least one variant"),
    (dict(betas={"rs1": 2}, maf={"rs1": .5}), "more than the total variance"),
    (dict(r2=.1, portability=0), "portability"),
    (dict(r2=.1, variants=5), "variants"),
])
def test_wrong_input(options, message):
    with pytest.raises(ValueError, match=message):
        op.PolygenicScore(**options)


def test_wrong_use():
    with pytest.raises(ValueError, match="gwas_n"):
        op.plan_score(op.PolygenicScore(heritability=.3))
    with pytest.raises(ValueError, match="PolygenicScore"):
        op.plan_score(.1)
    with pytest.raises(ValueError, match="heritability"):
        op.PolygenicScore(r2=.1).estimate_gwas_size(r2=.1)
    with pytest.raises(ValueError, match="below the heritability"):
        op.PolygenicScore(heritability=.3).estimate_gwas_size(r2=.3)
