"""P-values of Spearman's test must hold far out in the tail, where large panels need them."""
import math

import numpy as np
import pytest

import omnipower as op
from omnipower.formula import spearman_power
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
