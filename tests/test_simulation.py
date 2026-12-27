import csv
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.stats

from omnipower import spearman_p
from omnipower.layers import LogNormal, Normal
from omnipower.questions import correlation_design
from omnipower.simulation import _interval, draw, reject, spearman

REF = Path(__file__).parents[1] / "reference"
RNG = np.random.default_rng
X, Y = Normal(features=12), Normal(features=10)
THREE = {("X1", "Y1"): .30, ("X2", "Y2"): -.40, ("X3", "Y3"): .50}


@pytest.fixture
def reference():
    x, y = (np.loadtxt(REF / f, delimiter=",", skiprows=1) for f in ("x.csv", "y.csv"))
    with open(REF / "expected.csv", newline="") as f:
        rows = {(r["x"], r["y"]): (float(r["p"]), float(r["adjusted"]))
                for r in csv.DictReader(f)}
    design = correlation_design(X, Y, pairs={})
    expected = np.array([rows[pair] for pair in design.tested_ids])  # joined by ID
    assert len(rows) == 120
    return x, y, design, expected[:, 0], expected[:, 1]


def ours(p, n):
    """Our p-values for the correlations behind R's, which come from a t-test (exact=FALSE)."""
    t = scipy.stats.t.isf(p / 2, n - 2)
    return spearman_p(t / np.sqrt(n - 2 + t**2), n)


def test_matches_r_by_pair_id(reference):
    x, y, design, p, _ = reference
    assert np.allclose(spearman(x, y, design.tested), ours(p, len(x)), rtol=1e-10)


def test_bh_matches_r(reference):
    *_, p, adjusted = reference
    for alpha in (.05, .2, .5):
        assert (reject(p, alpha, "bh") == (adjusted <= alpha)).all()
    assert (adjusted <= .05).any()


def test_subset_is_aligned(reference):
    x, y, design, p, _ = reference
    tested = (np.array([5, 0]), np.array([7, 1]))
    assert np.allclose(spearman(x, y, tested), ours(p, len(x)).reshape(12, 10)[tested])


def test_perfect_ranks_have_the_permutation_floor():
    v = np.arange(10.0)[:, None]
    p = spearman(v, v, (np.array([0]), np.array([0])))
    assert p[0] == pytest.approx(2 / math.factorial(10))


def test_truth_and_population_correlation():
    d = correlation_design(X, Y, pairs=THREE)
    x, y, null, effect, _ = draw(d, 200_000, RNG(0), RNG(1))
    assert null.sum() == 117 and sorted(effect[~null]) == [-.40, .30, .50]
    observed = scipy.stats.spearmanr(x, y).statistic[:12, 12:].ravel()
    assert np.abs(observed - effect).max() < 0.012


def test_lognormal_gives_the_same_ranks():
    a = correlation_design(X, Y, pairs=THREE)
    b = correlation_design(LogNormal(.6, features=12), LogNormal(2, features=10), pairs=THREE)
    p = [spearman(*draw(d, 40, RNG(0), RNG(1))[:2], d.tested) for d in (a, b)]
    assert np.allclose(*p)


def test_identical_replicates_do_not_look_certain():
    low, high = _interval(np.full(20, .5))
    assert low < .4 and high > .6
