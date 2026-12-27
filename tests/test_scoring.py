import numpy as np
import pytest
import scipy.stats

from omnipower import spearman_p
from omnipower.layers import Normal
from omnipower.questions import correlation_design
from omnipower.simulation import draw, reject, run_test, score

P = np.array([.001, .012, .02, .035, .9])
X, Y = Normal(features=4), Normal(features=3)


@pytest.mark.parametrize("name, n", [
    (None, 4), ("bh", 4), ("by", 1), ("holm", 2), ("bonferroni", 1)])
def test_corrections(name, n):
    assert reject(P, .05, name).sum() == n
    shuffled = P[[3, 0, 4, 2, 1]]
    assert set(shuffled[reject(shuffled, .05, name)]) == set(P[:n])


def test_custom_correction():
    assert reject(P, .05, lambda p: np.minimum(p * 2, 1)).sum() == 3


@pytest.mark.parametrize("bad", [
    lambda p: p[:-1], lambda p: p * np.nan, lambda p: p + 5])
def test_bad_custom_correction(bad):
    with pytest.raises(ValueError, match="correction"):
        reject(P, .05, bad)


def three_rejections():
    rejected = np.zeros(120, bool)
    rejected[[0, 1, 50]] = True
    return rejected


def test_three_rejection_example():
    effect = np.zeros(120)
    effect[:3] = .30, -.40, .50
    s = score(three_rejections(), effect == 0, effect, [.30, .40])
    assert s["fdp"] == pytest.approx(1 / 3) and s["any_false"] and s["any_rejection"]
    assert s["targets"][.30] == (3, pytest.approx(2 / 3), True)
    assert s["targets"][.40] == (2, .5, True)


def test_same_rejections_under_complete_null():
    s = score(three_rejections(), np.ones(120, bool), np.zeros(120), [None])
    assert s["fdp"] == 1
    n, sensitivity, any_target = s["targets"][None]
    assert n == 0 and np.isnan(sensitivity) and np.isnan(any_target)


def test_no_discoveries():
    effect = np.array([.3, 0])
    s = score(np.zeros(2, bool), effect == 0, effect, [None])
    assert s["fdp"] == 0 and not s["any_rejection"] and s["targets"][None] == (1, 0, False)


def by_scipy(x, y, pairs):
    return {(a, b): spearman_p(scipy.stats.spearmanr(x[a], y[b]).statistic, len(x[a]))
            for a, b in reversed(pairs)}


def data(test=None):
    d = correlation_design(X, Y, pairs={("X2", "Y3"): .6}, test=test)
    return d, *draw(d, 30, np.random.default_rng(0), np.random.default_rng(1))[:2]


def test_custom_test_is_matched_by_id():
    assert np.allclose(run_test(*data(by_scipy)), run_test(*data()))


def drop(p):
    p.pop(("X1", "Y1"))


def extra(p):
    p["X9", "Y9"] = .5


def nan(p):
    p["X1", "Y1"] = np.nan


def large(p):
    p["X1", "Y1"] = 1.5


@pytest.mark.parametrize("spoil", [drop, extra, nan, large])
def test_bad_custom_test(spoil):
    def test(x, y, pairs):
        p = by_scipy(x, y, pairs)
        spoil(p)
        return p
    with pytest.raises(ValueError, match="test"):
        run_test(*data(test))


def test_custom_test_must_return_a_mapping():
    with pytest.raises(ValueError, match="keyed by pair"):
        run_test(*data(lambda x, y, pairs: [.5] * len(pairs)))
