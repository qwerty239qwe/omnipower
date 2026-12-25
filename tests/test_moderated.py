"""limma's moderated t-test."""

from pathlib import Path

import numpy as np
import pytest

from omnipower import LogNormal, Normal, plan_comparison
from omnipower.group_tests import t_test

REFERENCE = Path(__file__).parents[1] / "reference"


@pytest.mark.parametrize("name", ["varied", "equal", "constant"])
def test_matches_limma(name):
    table = np.loadtxt(REFERENCE / f"moderated_{name}.csv", delimiter=",", skiprows=1)
    x, want = table[:, :-1].T, table[:, -1]
    np.testing.assert_allclose(t_test(x[:5], x[5:], moderate=True), want, rtol=1e-6)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("moderate", [False, True])
def test_features_without_variation(moderate):
    flat = np.zeros((4, 6))
    assert (t_test(flat, flat, moderate) == 1).all()
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 4, 50))
    before = t_test(a, b, moderate)
    a[:, 0], b[:, 0] = 5, 5         # constant everywhere
    a[:, 1], b[:, 1] = 9, 0         # constant within each group
    p = t_test(a, b, moderate)
    assert p[0] == 1
    assert p[1] < .01 if moderate else p[1] == 1
    if not moderate:
        np.testing.assert_array_equal(p[2:], before[2:])


def used(layer, **effect):
    return plan_comparison(layer, **effect).estimate_power(10, simulations=2).test


def test_borrows_only_when_spreads_differ():
    varied = LogNormal(cv=[.4, .8])
    assert "limma" in used(varied, fold_change=2, changed_fraction=.5)
    for layer in (LogNormal(cv=.6, features=2), LogNormal(cv=[.6, .6]), LogNormal(cv=.6)):
        assert used(layer, fold_change=2, changed_fraction=.5) == "t-test"
    with pytest.raises(ValueError, match="simulation"):
        plan_comparison(varied, fold_changes={"F1": 2}, correction=None).estimate_power(
            20, method="formula")


def test_pilot_difference_between_groups_is_not_noise_or_effect():
    rng = np.random.default_rng(1)
    table, groups = rng.normal(size=(60, 30)), ["case"] * 30 + ["control"] * 30
    shifted = table.copy()
    shifted[:30] += 5
    a, b = (plan_comparison(Normal.from_pilot(t, groups=groups), cohens_ds={}).estimate_power(
        20, simulations=100) for t in (table, shifted))
    assert a.fwer == b.fwer < .15
