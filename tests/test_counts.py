import warnings

import numpy as np
import pytest

from omnipower import Counts, LogNormal, Normal, plan_correlation
from omnipower.simulation import spearman

RNG = np.random.default_rng


def power(x, **options):
    study = plan_correlation(x, LogNormal(cv=.6), rho=.5, effect_scale="underlying", **options)
    return study.estimate_power(60, simulations=2000).power


def test_mean_and_variance():
    c = Counts(mean=[5, 50], dispersion=[.5, 2])
    y = c.sample(RNG(0).standard_normal((400_000, 2)), RNG(1))
    assert y.mean(0) == pytest.approx(c.mean, rel=.02)
    assert y.var(0) == pytest.approx(c.mean + c.dispersion * c.mean**2, rel=.04)


def test_counting_noise_weakens_links():
    low, mid, high, deep = (power(Counts(mean=m, dispersion=.5)) for m in (1, 5, 200, 5000))
    assert low < mid < high
    assert deep == pytest.approx(power(LogNormal(cv=.6)), abs=.03)


def test_a_feature_that_is_always_zero_is_never_significant():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = spearman(np.zeros((20, 1)), RNG(0).standard_normal((20, 1)), ([0], [0]))
        rare = plan_correlation(Counts(mean=.01, dispersion=1), Normal(), rho=.9,
                                effect_scale="underlying")
        assert rare.estimate_power(10, simulations=50).power < .1
    assert p[0] == 1


def pilot(features=200, mean=50, dispersion=.5, n=30, seed=0):
    rng = RNG(seed)
    depth = np.exp(.5 * rng.standard_normal(n))[:, None]
    abundance = rng.gamma(1 / dispersion, mean * dispersion, (n, features))
    return rng.poisson(abundance * depth)


def test_pilot_is_adjusted_for_depth():
    y = pilot()
    whole = Counts.from_pilot(y)
    assert .35 < np.median(whole.dispersion) < .55
    part = Counts.from_pilot(y[:, :5], depth=y.sum(1))
    assert part.dispersion == pytest.approx(whole.dispersion[:5], rel=1e-9)
    assert part.mean == pytest.approx(whole.mean[:5], rel=1e-9)


def test_pilot_groups():
    y = np.vstack([pilot(seed=1), pilot(seed=2, mean=200)])
    depth = np.ones(60)
    groups = np.repeat([0, 1], 30)
    clean = Counts.from_pilot(y, groups=groups, depth=depth)
    raw = Counts.from_pilot(y, depth=depth)
    assert np.median(clean.dispersion) < .8 * np.median(raw.dispersion)


def test_scale_must_be_named():
    with pytest.raises(ValueError, match="underlying"):
        plan_correlation(Counts(5, .5), Normal(), rho=.4)
    with pytest.raises(ValueError, match="not supported for counts"):
        plan_correlation(Normal(), Counts(5, .5), rho=.4, effect_scale="observed")


def test_no_formula():
    study = plan_correlation(Counts(5, .5), Normal(), rho=.4, effect_scale="underlying")
    with pytest.raises(ValueError, match="no formula for counts"):
        study.estimate_power(50, method="formula")


@pytest.mark.parametrize("make, message", [
    (lambda: Counts(5, 0), "dispersion must be positive"),
    (lambda: Counts(0, 1), "mean must be positive"),
    (lambda: Counts.from_pilot(pilot() / 7), "whole numbers"),
    (lambda: Counts.from_pilot(-pilot()), "whole numbers"),
    (lambda: Counts.from_pilot(pilot() * (np.arange(200) != 3)), "every count is zero.*number 4"),
    (lambda: Counts.from_pilot(pilot(), depth=np.zeros(30)), "depth above zero")])
def test_errors(make, message):
    with pytest.raises(ValueError, match=message):
        make()
