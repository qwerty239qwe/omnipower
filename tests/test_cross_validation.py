"""Scores trained and tested in the same people, and one-sided tests."""
import json
import math

import numpy as np
import pytest
from scipy.stats import norm, truncnorm

import omnipower as op


def pooled_z(y, x, folds, rng):
    """z of a score of marginal effects, trained without the fold it is tested in, over all folds together."""
    n = len(y)
    fold, score = np.empty(n, int), np.empty(n)
    fold[np.argsort(y + 1e-6 * rng.random(n))] = np.arange(n) % folds
    for k in range(folds):
        train, test = fold != k, fold == k
        score[test] = (x[test] - x[train].mean(0)) @ (x[train].T @ (y[train] - y[train].mean()))
    return np.arctanh(np.corrcoef(score, y)[0, 1]) * math.sqrt(n - 3)


def people(n, variants, h2, rng, cases=None, prevalence=None):
    """Phenotype and genotypes; for a disease, those of a given number of cases."""
    b = rng.standard_normal(variants)
    b *= math.sqrt(h2 / (b @ b))
    if cases is None:
        x = rng.standard_normal((n, variants))
        return x @ b + rng.normal(0, math.sqrt(1 - h2), n), x
    cut = norm.isf(prevalence)
    liability = np.r_[truncnorm.rvs(cut, np.inf, size=cases, random_state=rng),
                      truncnorm.rvs(-np.inf, cut, size=n - cases, random_state=rng)]
    z = rng.standard_normal((n, variants))
    x = z + np.outer(liability, b) - (1 - math.sqrt(1 - h2)) / h2 * np.outer(z @ b, b)
    return np.r_[np.ones(cases), np.zeros(n - cases)], x


@pytest.mark.parametrize("n, folds, cases, prevalence", [
    (200, 5, None, None), (200, 2, None, None), (160, 5, 80, .1), (250, 10, 75, .3)])
def test_power_is_that_of_real_cross_validation(n, folds, cases, prevalence):
    rng, runs = np.random.default_rng(3), 600
    z = np.array([pooled_z(*people(n, 400, .5, rng, cases, prevalence), folds, rng) for _ in range(runs)])
    found = np.mean(z / math.sqrt(2) > norm.isf(.05))
    score = op.PolygenicScore(heritability=.5, variants=400, prevalence=prevalence)
    study = op.plan_score(score, folds=folds, one_sided=True, n_controls=cases and n - cases)
    planned = study.estimate_power(cases or n, method="formula").power
    assert found - .09 < planned < found + .05      # the plan is a little cautious


def test_ordinary_p_values_are_wrong():
    rng = np.random.default_rng(4)
    z = [pooled_z(rng.standard_normal(150), rng.standard_normal((150, 400)), 5, rng) for _ in range(1500)]
    assert np.std(z) == pytest.approx(math.sqrt(2), rel=.06)
    assert np.mean(np.array(z) > norm.isf(.05)) > .09


@pytest.mark.parametrize("variants", [50_000, 60_000])
def test_by_hand(variants):
    n, h2 = 4500, .2
    train = .8 * n * h2 / variants
    r = math.sqrt(h2 * train / (1 + train))
    by_hand = norm.cdf(math.atanh(r) * math.sqrt((n - 3) / 2) - norm.isf(.05))
    study = op.plan_score(op.PolygenicScore(heritability=h2, variants=variants), folds=5, one_sided=True)
    assert study.estimate_power(n, method="formula").power == pytest.approx(by_hand, abs=.005)


def test_training_grows_with_the_study():
    study = op.plan_score(op.PolygenicScore(heritability=.2, variants=50_000), folds=5, one_sided=True)
    r = study.estimate_sample_size(method="formula")
    assert 4400 < r.n < 4450 and r.power >= .8 > study.estimate_power(r.n - 20, method="formula").power
    curve = study.estimate_power_curve([2000, 4000, 8000], method="formula")
    effects = [v.effect for v in curve.results]
    assert effects == sorted(effects) and effects[0] < effects[-1]
    ill = op.PolygenicScore(heritability=.2, prevalence=.3, variants=50_000)
    r = op.plan_score(ill, folds=5, one_sided=True, ratio=70 / 30).estimate_power(1350, method="formula")
    assert (r.n, r.n_controls, r.n_total) == (1350, 3150, 4500) and r.power == pytest.approx(.427, abs=.005)


@pytest.mark.parametrize("options, plan, n", [
    (dict(heritability=.5, variants=400), dict(folds=5, one_sided=True), 200),
    (dict(heritability=.5, variants=400, prevalence=.1), dict(folds=5, ratio=2), 60),
    (dict(r2=.05), dict(one_sided=True), 120),
    (dict(odds_ratio=1.5), dict(one_sided=True), 60),
    (dict(odds_ratio=1 / 1.5), dict(one_sided=True), 60),
    (dict(betas={"rs1": .4}, maf={"rs1": .3}), dict(one_sided=True), 90),
])
def test_both_methods_agree(options, plan, n):
    study = op.plan_score(op.PolygenicScore(**options), **plan)
    formula, simulated = (study.estimate_power(n, method=m, simulations=3000).power for m in ("formula", "simulation"))
    assert .3 < formula < .95 and simulated == pytest.approx(formula, abs=.03)


@pytest.mark.parametrize("options", [dict(r2=1e-9), dict(odds_ratio=1 + 1e-6), dict(odds_ratio=1 - 1e-6)])
def test_one_sided_error_rate(options):
    study = op.plan_score(op.PolygenicScore(**options), one_sided=True)
    assert study.estimate_power(50, method="formula").power == pytest.approx(.05, abs=.001)
    assert study.estimate_power(50, simulations=4000).power == pytest.approx(.05, abs=.012)


def test_one_sided_is_twice_the_alpha_in_the_expected_direction():
    score = op.PolygenicScore(r2=.05)
    one = op.plan_score(score, one_sided=True).estimate_power(100, method="formula").power
    two = op.plan_score(score, alpha=.1).estimate_power(100, method="formula").power
    assert one == pytest.approx(two, abs=1e-3) and one < two


def test_the_result_shows_what_it_assumes():
    score = op.PolygenicScore(heritability=.2, variants=50_000)
    text = str(op.plan_score(score, folds=5, one_sided=True).estimate_power(4500, method="formula"))
    assert "n = 4500 participants, 5-fold cross-validation (training: 3600)" in text
    assert "score: explains 0.28% of the trait; heritability 0.2, 50,000 independent variants" in text
    assert "power: 81.2%\n" in text and "one-sided linear regression, alpha 0.05" in text
    assert "permutation test" in text and "link" not in text

    ill = op.PolygenicScore(heritability=.2, prevalence=.3)
    text = str(op.plan_score(ill, folds=5, ratio=2).estimate_power(1500, method="formula"))
    assert "n = 1500 cases and 3000 controls, 5-fold cross-validation (training: 1200 and 2400)" in text
    assert "heritability 0.2 (liability scale), prevalence 0.3, 60,000 independent variants" in text

    known = op.PolygenicScore(heritability=.3, gwas_n=100_000)
    text = str(op.plan_score(known, dropout=.1).estimate_power(76, method="formula"))
    assert "n = 76 participants (recruit 85), none of them in the GWAS" in text
    assert "explains 10% of the trait; GWAS of 100,000, heritability 0.3, 60,000 independent variants" in text
    assert "two-sided linear regression" in text and "permutation" not in text
    text = str(op.plan_score(op.PolygenicScore(r2=.05)).estimate_power(50, method="formula"))
    assert "score: explains 5% of the trait\n" in text
    text = str(op.plan_score(op.PolygenicScore(odds_ratio=1.5)).estimate_power(97, method="formula"))
    assert "n = 97 cases and 97 controls, none of them in the GWAS" in text
    assert "cases score 0.41 SDs higher than controls; odds ratio 1.5 per SD" in text and "two-sided t-test" in text


def test_summary_and_record():
    score = op.PolygenicScore(heritability=.2, variants=50_000)
    r = op.plan_score(score, folds=5, one_sided=True).estimate_power(4500, method="formula")
    text = " ".join(r.summarize().split())
    assert "trained and tested in the same participants by 5-fold cross-validation, with 3,600 for training" in text
    assert "using one-sided linear regression on the score at a significance level of 5%" in text
    assert "Cross-validation folds 5 chosen" in text and "Training participants 3,600 calculated" in text
    assert "GWAS participants" not in text
    record = r.to_dict()
    json.dumps(record)
    assert record["design"]["one_sided"] is True and record["design"]["x"]["folds"] == 5
    ill = op.PolygenicScore(heritability=.2, prevalence=.3)
    text = " ".join(op.plan_score(ill, folds=5, one_sided=True).estimate_power(500, method="formula").summarize().split())
    assert "using a one-sided t-test" in text and "Training participants (cases, controls) 400, 400 calculated" in text
    text = " ".join(op.plan_score(op.PolygenicScore(r2=.05)).estimate_power(50, method="formula").summarize().split())
    assert "None of them took part in the GWAS behind the score" in text


@pytest.mark.parametrize("options, plan, message", [
    (dict(heritability=.2, gwas_n=1000), dict(folds=5), "omit gwas_n"),
    (dict(r2=.05), dict(folds=5), "folds requires .*heritability"),
    (dict(heritability=.2, portability=.5), dict(folds=5), "portability"),
    (dict(heritability=.2), dict(folds=1), "folds must be"),
    (dict(heritability=.2), dict(folds=2.5), "folds must be"),
    (dict(heritability=.2), dict(folds=5, test=lambda x, y, pairs: {}), "custom test"),
    (dict(r2=.05), dict(one_sided=True, test=lambda x, y, pairs: {}), "custom test"),
    (dict(heritability=.2), {}, "folds"),
])
def test_wrong_input(options, plan, message):
    with pytest.raises(ValueError, match=message):
        op.plan_score(op.PolygenicScore(**options), **plan)


def test_wrong_use():
    study = op.plan_score(op.PolygenicScore(heritability=.2), folds=15)
    with pytest.raises(ValueError, match="at least 30"):
        study.estimate_power(29)
    with pytest.raises(ValueError, match="cutoffs"):
        study.estimate_power(500, cutoffs=[.1])
    assert op.plan_score(op.PolygenicScore(heritability=.5, variants=100, prevalence=.1), folds=2,
                         ratio=.5).estimate_power(8, simulations=50).n_controls == 4
