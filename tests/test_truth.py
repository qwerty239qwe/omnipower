"""With correlated layers, what is truly linked must be known exactly."""

import numpy as np
import pytest

from omnipower import Normal, plan_correlation
from omnipower.questions import latent

RNG = np.random.default_rng


def pilot(p, seed, names=None):
    rng = RNG(seed)
    z = rng.standard_normal((60, 3)) @ rng.standard_normal((3, p)) + rng.standard_normal((60, p))
    layer = Normal.from_pilot(z)
    layer.ids = names
    return layer


def duo(r, names, n=4000):
    """Two features correlated at about r."""
    z = RNG(0).standard_normal((n, 2))
    z[:, 1] = r * z[:, 0] + np.sqrt(1 - r**2) * z[:, 1]
    layer = Normal.from_pilot(z)
    layer.ids = names
    return layer


PAIRS = {("X1", "Y1"): .5, ("X1", "Y2"): -.4, ("X1", "Y3"): .4,    # x drives
         ("X2", "Y5"): .4, ("X3", "Y5"): .3,                       # y drives
         ("X6", "Y8"): .6,
         ("X7", "Y6"): .3, ("X8", "Y6"): .3, ("X7", "Y7"): .3, ("X8", "Y7"): -.2}   # shared


@pytest.mark.parametrize("reliability", [(1, 1), (.9, .95)])
def test_truth_matches_simulation(reliability):
    study = plan_correlation(pilot(9, 1), pilot(8, 2), pairs=PAIRS, reliability=reliability,
                             effect_scale="underlying")
    population, effect, chosen = study.design.truth(None)
    effect = effect.reshape(9, 8)
    x, y = population.draw(400_000, RNG(0))
    r = np.corrcoef(x.T, y.T)[:9, 9:]
    assert np.abs(latent(effect) * np.sqrt(np.prod(reliability)) - r).max() < .01
    assert all(effect[int(a[1]) - 1, int(b[1]) - 1] == rho for (a, b), rho in PAIRS.items())
    assert chosen.sum() == len(PAIRS)


def test_side_effects_are_true_but_not_targets():
    x, y = duo(.5, ("IL6", "TNF")), Normal(features=["M1", "M2"])
    study = plan_correlation(x, y, pairs={("IL6", "M1"): .4})
    effect = study.design.truth(None)[1].reshape(2, 2)
    assert effect[1, 0] == pytest.approx(.2, abs=.02) and (effect[:, 1] == 0).all()
    r = study.estimate_power(2000, simulations=30)
    assert r.at().n_targets == 1 and r.at().power == 1
    assert r.fwer < .4                  # TNF-M1 is found every time, and is not false
    r = study.estimate_power(2000, cutoffs=[.15, .3], simulations=30)
    assert [r.by_cutoff[c].n_targets for c in (.15, .3)] == [2, 1]


def test_unlinked_features_stay_null():
    study = plan_correlation(pilot(20, 1), pilot(15, 2), rho=.5, partner_fraction=.2, partners=2)
    effect, chosen = (v.reshape(20, 15) for v in study.design.truth(RNG(0))[1:])
    a, b = ~chosen.any(1), ~chosen.any(0)
    assert (effect[np.ix_(a, b)] == 0).all() and a.any() and b.any()
    assert study.estimate_power(40, simulations=20).fdr is not None


def test_no_nulls_left():
    r = plan_correlation(Normal(), Normal(features=4), rho=.4,
                         partners=4).estimate_power(30, simulations=20)
    assert r.fdr is None and "truly linked" in r.unavailable["fdr"]


def test_shared_partners_with_a_pilot():
    study = plan_correlation(pilot(10, 1), pilot(30, 2), rho=.35, partner_fraction=.5, partners=8)
    population, *truth = study.design.truth(RNG(3))
    effect, chosen = (v.reshape(10, 30) for v in truth)
    x, y = population.draw(300_000, RNG(0))
    r = np.corrcoef(x.T, y.T)[:10, 10:]
    assert np.abs(r - latent(effect)).max() < .012 and set(effect[chosen]) == {.35}


def test_reliability_cannot_contradict_the_pilot():
    with pytest.raises(ValueError, match="x pilot has two features correlated at 0.9"):
        plan_correlation(duo(.9, None), Normal(), pairs={("X1", "Y1"): .3},
                         reliability=(.5, 1), effect_scale="underlying")


def test_formula_with_pilots():
    study = plan_correlation(pilot(9, 1), pilot(8, 2), pairs=PAIRS, correction="bonferroni")
    assert study.estimate_power(60, method="formula").power == pytest.approx(
        study.estimate_power(60).power, abs=.03)
    with pytest.raises(ValueError, match="cutoffs with pilot"):
        study.estimate_power(60, cutoffs=[.3], method="formula")


def test_detectable_effect_with_a_pilot():
    r = plan_correlation(pilot(6, 1), Normal(features=5), partner_fraction=.2).estimate_detectable_effect(
        60, simulations=100)
    assert .3 < r.effect < .8
