"""P-values of Spearman's test must hold far out in the tail, where large panels need them."""
import math
from collections import defaultdict
from itertools import product

import numpy as np
import pytest
import scipy.stats
from scipy.stats import mannwhitneyu

import omnipower as op
from omnipower.formula import spearman_power
from omnipower.link_tests import rank_p, ranks_p
from omnipower.simulation import _unit_ranks, reject, spearman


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


def exact_tables(rows, cols):
    """The same for repeated values: how many people share each value, lowest first."""
    n = sum(rows)
    u, v = (2 * np.cumsum(c) - np.array(c) - n for c in (rows, cols))       # centred ranks, doubled
    state = {tuple(cols): {0: 1.}}          # people of y left to place -> sum so far -> ways
    for people, a in zip(rows, u.tolist()):
        new = defaultdict(lambda: defaultdict(float))
        for left, sums in state.items():
            for put in product(*(range(min(people, k) + 1) for k in left)):
                if sum(put) == people:
                    ways = math.prod(map(math.comb, left, put))
                    add = a * sum(k * b for k, b in zip(put, v.tolist()))
                    after = new[tuple(k - q for k, q in zip(left, put))]
                    for s, w in sums.items():
                        after[s + add] += w * ways
        state = new
    (sums,) = state.values()
    size = math.sqrt((rows * u.astype(float)**2).sum() * (cols * v.astype(float)**2).sum())
    total, chance = np.array(list(sums)), np.array(list(sums.values()))
    strong, back = np.unique(np.abs(total), return_inverse=True)
    return strong / size, (np.bincount(back, chance)[::-1].cumsum()[::-1] / chance.sum())


def shared(counts):
    """Centred ranks of one feature with this many people at each value."""
    return _unit_ranks(np.repeat(np.arange(len(counts)), counts)[:, None])


PATTERNS = [((20, 5), (20, 5)), ((20, 5), (15, 10)), ((13, 12), (13, 12)), ((5, 20), (20, 5)),      # yes or no
            ((17, 5, 3), (17, 5, 3)), ((15, 6, 3, 1), (16, 6, 2, 1)), ((40, 6, 3, 1), (38, 8, 3, 1)),   # low counts
            ((20, 1, 1, 1, 1, 1), (20, 1, 1, 1, 1, 1)), ((5, 5, 15), (16, 5, 4)),       # zeros; a ceiling
            ((3, 17, 5), (4, 17, 4)), ((2, 21, 2), (2, 21, 2)), ((8, 9, 8), (8, 9, 8)),     # most in the middle
            ((13, 12), (5, 5, 5, 5, 5)), ((3, 2, 20), (2, 20, 3)), ((80, 15, 5), (85, 10, 5))]


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("rows, cols", PATTERNS)
def test_repeated_values_against_every_table(rows, cols, sign):
    rho, p = exact_tables(rows, cols)
    x, y = shared(rows), shared(cols)
    possible = (rho > 1e-9) & (rho <= abs(np.sort(x[:, 0]) @ np.sort(y[:, 0])[::sign]) + 1e-9)
    rho, p, first = rho[possible], p[possible], np.zeros(possible.sum(), int)
    ours = ranks_p(sign * rho, x, y, first, first)
    assert (ours >= rank_p(rho, len(x)) * (1 - 1e-12)).all()
    assert p[ours <= .05].max(initial=0) < .06
    if (p < .05).any():
        ratio = (p / ours)[p < .05]
        assert ratio.max() < 7 and np.median(ratio) < 2       # up to 1e19 for ranks without repeats
    if len(rows) == len(cols) == 2:
        assert ours[ours < .1] == pytest.approx(p[ours < .1])


@pytest.mark.parametrize("zeros, people", [(.5, 25), (.8, 25), (.8, 50)])
def test_large_panels_with_zeros_stay_near_5_percent(zeros, people):
    rng, low = np.random.default_rng(1), scipy.stats.norm.ppf(zeros)
    false = [reject(spearman(*(np.maximum(rng.normal(size=(people, k)), low) for k in (268, 266)),
                             None, .05, True), .05, "bh").any() for _ in range(300)]
    assert np.mean(false) < .09     # 15%, 100% and 90% without this


@pytest.mark.parametrize("rows, cols", [((5, 90, 5), (4, 91, 5)), ((8, 88, 4), (6, 88, 6)), ((3, 44, 3), (2, 46, 2)),
                                        ((2, 3, 50, 3, 2), (1, 4, 50, 3, 2))])
def test_most_people_in_the_middle(rows, cols):
    """Such as losses and gains of a gene. Who agrees decides nearly everything there."""
    rho, p = exact_tables(rows, cols)
    x, y, far = shared(rows), shared(cols), (p < .01) & (p > 1e-9)
    ours = ranks_p(rho[far], x, y, *np.zeros((2, far.sum()), int))
    ratio = p[far] / ours
    assert np.median(ratio) < 1.2 and ratio.max() < (1.01 if len(rows) == 3 else 2.5)


@pytest.mark.parametrize("shares", [(.05, .9, .05), (.02, .03, .9, .03, .02)])
def test_large_panels_of_losses_and_gains_stay_near_5_percent(shares):
    rng = np.random.default_rng(3)
    false = [reject(spearman(*(rng.choice(len(shares), (100, k), p=shares) for k in (268, 266)), None, .05, True),
                    .05, "bh").any() for _ in range(100)]
    assert np.mean(false) < .1          # 16% and 26% if tables are not counted one by one


@pytest.mark.parametrize("n, yes", [(14, 7), (25, 12), (25, 4), (60, 30)])
def test_yes_no_against_a_continuous_feature(n, yes):
    """There, Spearman's test is the Mann-Whitney test, whose p-values are known."""
    rng = np.random.default_rng(n)
    x = np.arange(n) < yes
    for shift in (0, 1, 2, 4, 40):
        y = rng.normal(size=n) + shift * x
        exact = mannwhitneyu(y[x], y[~x], method="exact").pvalue
        for a, b in ((x, y), (y, ~x)):
            p = op.spearman_test(a, b)[1].item()
            assert p >= min(exact, .1) * (1 - 1e-9)     # above that they stay approximate
            assert p <= exact * 1.2 or yes == 4 or exact > .05


def test_large_panels_of_yes_no_against_continuous_features_stay_near_5_percent():
    rng = np.random.default_rng(5)
    false = [reject(spearman(rng.random((25, 268)) < .5, rng.normal(size=(25, 266)), None, .05, True),
                    .05, "bh").any() for _ in range(400)]
    assert np.mean(false) < .075        # 9.6% if the exact p-values are not used


@pytest.mark.parametrize("share", [.1, .2, .5])
def test_large_panels_of_yes_no_features_stay_near_5_percent(share):
    rng = np.random.default_rng(2)
    false = [reject(spearman(*(rng.random((25, k)) < share for k in (268, 266)), None, .05, True),
                    .05, "bh").any() for _ in range(300)]
    assert np.mean(false) < .09     # 37%, 13% and 97% without this


def test_together_or_one_by_one():
    """The shortcuts of a plan, and many features at once, change nothing."""
    rng = np.random.default_rng(4)
    x, y = (np.column_stack([rng.poisson(.3, (25, 40)), rng.integers(-1, 2, (25, 20)), rng.normal(size=(25, 10)),
                             np.maximum(rng.normal(size=(25, 30)), .5), np.minimum(rng.normal(size=(25, 20)), -.3)])
            for _ in range(2))
    y[:, :60] = np.where(rng.random((25, 60)) < .7, x[:, :60], y[:, :60])       # some real links
    p = op.spearman_test(x, y)[1]
    alone = np.array([[op.spearman_test(x[:, i], y[:, j])[1].item() for j in range(0, 120, 7)] for i in range(0, 120, 7)])
    assert np.allclose(p[::7, ::7], alone, rtol=1e-9, atol=0)
    fast = spearman(x, y, None, .05, True)
    assert np.array_equal(reject(fast, .05, "bh"), reject(p.ravel(), .05, "bh"))
    assert reject(fast, .05, "bh").sum() > 10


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
    with pytest.raises(ValueError, match="same participants"):
        op.spearman_test(x, y[:20])
    with pytest.raises(ValueError, match="missing"):
        op.spearman_test(np.where(x > 1, np.nan, x), y)
    with pytest.raises(ValueError, match="at least 10"):
        op.spearman_test(x[:9], y[:9])
