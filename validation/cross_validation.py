"""Is the power right for scores trained and tested in the same people?

    python validation/cross_validation.py small      studies of 160 to 400 people, 1 to 2 minutes
    python validation/cross_validation.py full       4,500 people, 50,000 variants, half a minute, 0.5 GB

Simulates people with independent variants, trains a score of marginal effects without one fold at a time, and tests
the predictions of all folds together, one-sided. plan_score says that this is worth half as many independent people,
which means that the z of an ordinary test has to be divided by sqrt(2).
"""
import sys
from math import sqrt

import numpy as np
from scipy.stats import norm, truncnorm

import omnipower as op

CUT = norm.isf(.05)


def planned(n, variants, h2, folds, cases=None, prevalence=None):
    study = op.plan_score(op.PolygenicScore(heritability=h2, variants=variants, prevalence=prevalence), folds=folds,
                          one_sided=True, n_controls=cases and n - cases)
    return study.estimate_power(cases or n, method="formula").power


def people(rng, n, variants, h2, cases, prevalence):
    """Phenotype and genotypes. h2 = 0: nothing to find."""
    b = rng.standard_normal(variants)
    b *= sqrt(h2 / (b @ b))
    if cases is None:
        x = rng.standard_normal((n, variants))
        return x @ b + rng.normal(0, sqrt(1 - h2), n), x
    cut = norm.isf(prevalence)
    liability = np.r_[truncnorm.rvs(cut, np.inf, size=cases, random_state=rng),
                      truncnorm.rvs(-np.inf, cut, size=n - cases, random_state=rng)]
    z = rng.standard_normal((n, variants))      # then genotypes of people with this liability
    x = z + np.outer(liability, b) - (0 if h2 == 0 else (1 - sqrt(1 - h2)) / h2) * np.outer(z @ b, b)
    return np.r_[np.ones(cases), np.zeros(n - cases)], x


def pooled_z(rng, y, x, folds):
    n = len(y)
    fold, score = np.empty(n, int), np.empty(n)
    fold[np.argsort(y + 1e-6 * rng.random(n))] = np.arange(n) % folds       # as many cases in each
    for k in range(folds):
        train, test = fold != k, fold == k
        score[test] = (x[test] - x[train].mean(0)) @ (x[train].T @ (y[train] - y[train].mean()))
    return np.arctanh(np.corrcoef(score, y)[0, 1]) * sqrt(n - 3)


def small(runs=1000):
    for n, variants, folds, cases, prevalence in [
            (200, 500, 5, None, None), (200, 500, 2, None, None), (200, 500, 10, None, None), (200, 500, 50, None, None),
            (90, 100, 5, None, None), (160, 500, 5, 80, .1), (160, 500, 10, 80, .1), (300, 500, 5, 90, .3),
            (400, 500, 5, 40, .1), (100, 100, 5, 50, .05)]:
        rng, h2 = np.random.default_rng(0), .5
        none, some = (np.array([pooled_z(rng, *people(rng, n, variants, h, cases, prevalence), folds)
                                for _ in range(runs)]) for h in (0, h2))
        print(f"{n} people{f', {cases} cases' if cases else ''}, {variants} variants, {folds} folds: false positives "
              f"{np.mean(none > CUT):.1%}, divided by 1.41 {np.mean(none > CUT * sqrt(2)):.1%}; power "
              f"{np.mean(some > CUT * sqrt(2)):.1%}, planned {planned(n, variants, h2, folds, cases, prevalence):.1%}", flush=True)


def full(n=4500, variants=50_000, h2=.2, folds=5, runs=1000):
    """One set of people with many phenotypes, for which their similarity is all that matters."""
    rng = np.random.default_rng(0)
    alike = np.zeros((n, n), np.float32)
    for _ in range(variants // 1000):
        x = rng.standard_normal((n, 1000), np.float32)
        alike += x @ x.T
    alike /= variants
    fold = np.arange(n) % folds
    others = alike * (fold[:, None] != fold)
    for h in (0, h2):
        root = np.linalg.cholesky(h * alike + (1 - h) * np.eye(n, dtype=np.float32))
        y = root @ rng.standard_normal((n, runs), np.float32)
        y -= y.mean(0)
        score = others @ y
        score -= score.mean(0)
        z = np.arctanh((score * y).sum(0) / np.sqrt((score**2).sum(0) * (y**2).sum(0))) * sqrt(n - 3)
        print(f"h2 {h}: significant {np.mean(z > CUT):.1%}, divided by 1.41 {np.mean(z > CUT * sqrt(2)):.1%}", flush=True)
    print(f"planned {planned(n, variants, h2, folds):.1%}")


if __name__ == "__main__":
    {"small": small, "full": full}[sys.argv[1]]()
