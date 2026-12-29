"""Yes/no data."""

import numpy as np
import pytest
from scipy.stats import fisher_exact

import omnipower as op
from omnipower.group_tests import fisher


def test_matches_scipy():
    rng = np.random.default_rng(0)
    for n, m in ((6, 6), (12, 30), (45, 20)):
        a, b = (rng.random((n, 25)) < .3).astype(float), (rng.random((m, 25)) < .6).astype(float)
        want = [fisher_exact([[x, n - x], [y, m - y]])[1]
                for x, y in zip(a.sum(0).astype(int), b.sum(0).astype(int))]
        np.testing.assert_allclose(fisher(a, b), want, rtol=1e-9)


FIXED = dict(odds_ratio=10, n_controls=10)


def test_exact_formula():
    s = op.plan_comparison(op.Binary(.21), **FIXED)
    got = [r.power for r in s.estimate_power_curve([30, 31, 32, 33], method="formula").results]
    np.testing.assert_allclose(got, [.76561, .81155, .79399, .81881], atol=1e-5)
    assert s.estimate_power(31, simulations=4000).power == pytest.approx(.81155, abs=.02)


def test_smallest_n_despite_uneven_power():
    s = op.plan_comparison(op.Binary(.21), **FIXED)
    r = s.estimate_sample_size(method="formula")
    assert r.n == 31
    assert "32" in " ".join(r.notes)
    note = " ".join(s.estimate_sample_size(simulations=100).notes)
    assert "a smaller n may also be sufficient" in note


def test_rare_features_in_tiny_groups():
    r = op.plan_comparison(op.Binary(.01, features=50), odds_ratio=2).estimate_power(
        3, simulations=50)
    assert r.power == 0 and r.fdr == 0


def test_pilot():
    table = np.array([[0, 1], [1, 1], [0, 0], [1, 1], [1, 1], [1, 0], [1, 1], [0, 1]])
    groups = ["c"] * 4 + ["p"] * 4
    np.testing.assert_allclose(op.Binary.from_pilot(table).p, [.625, .75])
    np.testing.assert_allclose(op.Binary.from_pilot(table, groups=groups, control="c").p, [.5, .75])
    with pytest.raises(ValueError, match="control="):
        op.plan_comparison(op.Binary.from_pilot(table, groups=groups), odds_ratio=2)
    with pytest.raises(ValueError, match="0 and 1"):
        op.Binary.from_pilot(table * 2)
    with pytest.raises(ValueError, match="same value"):
        op.Binary.from_pilot(np.ones((5, 1)))


def test_limits():
    for p in (0, 1, 1.2):
        with pytest.raises(ValueError, match="between 0 and 1"):
            op.Binary(p)
    with pytest.raises(ValueError, match="Binary"):
        op.plan_correlation(op.Binary(.3), op.Normal(), rho=.5)
    with pytest.raises(ValueError, match="simulation"):
        op.plan_comparison(op.Binary(.3), odds_ratio=1.1).estimate_power(5000, method="formula")
