"""P-values of Spearman's test must hold far out in the tail, where large panels need them."""
import math
from itertools import combinations, permutations

import numpy as np
import pytest
import scipy.stats

import omnipower as op
from omnipower.formula import spearman_power
from omnipower.link_tests import rank_p
from omnipower.simulation import reject, spearman


def exact(n):
    """Every rho that n people can give, and how often nothing linked gives one as strong."""
    ways = np.zeros((1 << n, n * (n + 1) * (2 * n + 1) // 6 + 1))
    ways[0, 0] = 1
    for people in range(1, 1 << n):
        k = people.bit_count()
        for j in range(n):
            if people >> j & 1:
                ways[people, k * (j + 1):] += ways[people ^ 1 << j, :-k * (j + 1)]
    count, middle = ways[-1], n * (n + 1)**2 / 4
    total = np.arange(len(count))
    at = (count > 0) & (total > middle)
    return (total[at] - middle) / (n * (n * n - 1) / 12), 2 * (count[::-1].cumsum()[::-1] / count.sum())[at]


@pytest.mark.parametrize("n", [10, 12])
def test_close_to_counting_every_order(n):
    rho, p = exact(n)
    assert p[-1] == pytest.approx(2 / math.factorial(n))
    ratio = p / op.spearman_p(rho, n)
    assert (ratio[p < .1] > .85).all() and (ratio[p > 1e-4] < 1.4).all()


# (n, rho, p) from simulating ever rarer orders, step by step: two runs agreed within 2%.
FAR_OUT = [(25, .62538, 1.07e-3), (25, .82231, 1.27e-6), (25, .91769, 8.05e-10),
           (50, .45431, 1.04e-3), (50, .63669, 1.21e-6), (50, .75088, 1.26e-9),
           (100, .32443, 1.04e-3), (100, .46844, 1.20e-6), (100, .57019, 1.24e-9),
           (200, .23092, 1.04e-3), (200, .33757, 1.19e-6), (200, .41671, 1.24e-9)]


@pytest.mark.parametrize("n, rho, p", FAR_OUT)
def test_far_tail(n, rho, p):
    assert op.spearman_p([rho, -rho], n) == pytest.approx([p, p], rel=.12)


def test_large_panels_of_unlinked_features_stay_near_5_percent():
    rng = np.random.default_rng(0)
    false = [reject(spearman(rng.normal(size=(25, 268)), rng.normal(size=(25, 266)), None, .05, True),
                    .05, "bh").any() for _ in range(600)]
    assert np.mean(false) < .08     # 12% by the usual formula


def test_the_formula_uses_the_same_cutoff():
    for n, alpha in ((12, .05), (25, 1e-6), (100, 1e-9)):
        assert spearman_power(np.array([1e-9]), n, alpha)[0] < 1.2 * alpha
        # half the studies pass when the true rho sits on the cutoff
        grid = np.linspace(.01, .99, 9801)
        cutoff = grid[op.spearman_p(grid, n) <= alpha][0]
        assert spearman_power(np.array([cutoff]), n, alpha)[0] == pytest.approx(.5, abs=.01)


def test_input():
    assert np.isnan(op.spearman_p(np.nan, 20))      # a constant feature
    assert op.spearman_p(0, 20) == 1
    with np.errstate(all="raise", under="ignore"):
        assert (op.spearman_p([.95, 1], [[5_000], [1_000_000]]) == 0).all()
    assert op.spearman_p([[.5, .6]], [[20, 30]]).shape == (1, 2)
    with pytest.raises(ValueError, match="between -1 and 1"):
        op.spearman_p(1.2, 20)
    with pytest.raises(ValueError, match="at least 10"):
        op.spearman_p(.5, 9)


def exact_with_zeros(n, a, b):
    """Every rho when a people are above zero in x and b in y, and how often chance gives one as strong."""
    x, y = (scipy.stats.rankdata(np.r_[np.zeros(n - k), np.arange(1, k + 1)]) - (n + 1) / 2 for k in (a, b))
    size, rho, weight = math.sqrt((x @ x) * (y @ y)), [], []
    u, v = x[-a:] - x[0], y[-b:] - y[0]
    for k in range(max(0, a + b - n), min(a, b) + 1):
        ways = math.comb(n - a, b - k) * math.factorial(b - k)      # for the rest of y, among zeros of x
        for some in combinations(range(a), k):
            for other in permutations(range(b), k):
                rho.append((u[list(some)] @ v[list(other)] - u.sum() * v.sum() / n) / size)
                weight.append(ways)
    rho, back = np.unique(np.abs(np.round(rho, 9)), return_inverse=True)
    chance = np.bincount(back, weight) / sum(weight)
    return rho, chance[::-1].cumsum()[::-1]


@pytest.mark.parametrize("n, a, b", [(15, 5, 5), (25, 5, 5), (25, 6, 4), (50, 6, 6), (100, 6, 5)])
def test_zeros_against_every_arrangement(n, a, b):
    rho, p = exact_with_zeros(n, a, b)
    ours = rank_p(rho, n, n - a, n - b)
    assert (ours >= rank_p(rho, n) * (1 - 1e-12)).all()
    far = (p < .01) & (p > 1e-9)
    ratio = (p / ours)[far]
    assert .9 < np.median(ratio) < 1.1 and np.mean(ratio > 1.5) < .1
    assert ratio.max() < 4      # just before one more shared person is needed; 1,000s without this


@pytest.mark.parametrize("zeros, people", [(.5, 25), (.8, 25), (.8, 50)])
def test_large_panels_with_zeros_stay_near_5_percent(zeros, people):
    rng, low = np.random.default_rng(1), scipy.stats.norm.ppf(zeros)
    false = [reject(spearman(*(np.maximum(rng.normal(size=(people, k)), low) for k in (268, 266)),
                             None, .05, True), .05, "bh").any() for _ in range(300)]
    assert np.mean(false) < .09     # 15%, 100% and 90% without this


def test_features_with_different_numbers_of_zeros():
    rho, zeros_x, zeros_y = np.array([.6, .8, .7, .9]), np.array([20, 5, 12, 1]), np.array([18, 9, 2, 22])
    together = rank_p(rho, 25, zeros_x, zeros_y)
    assert np.allclose(together, [rank_p(np.array([r]), 25, i, j)[0] for r, i, j in zip(rho, zeros_x, zeros_y)])
    assert (together > 0).all() and (together < .05).all()


def test_spearman_test():
    rng = np.random.default_rng(3)
    x, y = np.maximum(rng.normal(size=(30, 4)), .3), rng.normal(size=(30, 3))
    y[:, 0] = np.minimum(y[:, 0], 0)        # many share the highest value: the same problem
    rho, p = op.spearman_test(x, y)
    assert rho.shape == p.shape == (4, 3)
    assert np.allclose(rho, scipy.stats.spearmanr(x, y).statistic[:4, 4:])
    assert np.allclose(p.ravel(), spearman(x, y, None))
    assert np.allclose(p[:, 1], rank_p(rho[:, 1], 30))      # no zeros in y: nothing to add
    assert np.allclose(op.spearman_test(x, -y)[1], p)
    alone = op.spearman_test(x[:, 0], y[:, 0])
    assert alone[1].shape == (1, 1) and alone[1][0, 0] == pytest.approx(p[0, 0])
    with pytest.raises(ValueError, match="same people"):
        op.spearman_test(x, y[:20])
    with pytest.raises(ValueError, match="missing"):
        op.spearman_test(np.where(x > 1, np.nan, x), y)
    with pytest.raises(ValueError, match="at least 10"):
        op.spearman_test(x[:9], y[:9])
