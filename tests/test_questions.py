import numpy as np
import pytest

from omnipower.layers import Normal
from omnipower.questions import correlation_design, rank

X, Y = Normal(features=12), Normal(features=10)
THREE = {("X1", "Y1"): .30, ("X2", "Y2"): -.40, ("X3", "Y3"): .50}
RNG = np.random.default_rng


def test_default_ids_and_family():
    d = correlation_design(X, Y, pairs=THREE)
    assert d.family_size == 120 and len(set(d.tested_ids)) == 120
    assert d.tested_ids[0] == ("X1", "Y1") and d.tested_ids[1] == ("X1", "Y2")


def test_supplied_effects_are_kept_exactly():
    i, j, rho = correlation_design(X, Y, pairs=THREE).links(RNG(0))
    assert list(zip(i, j, rho)) == [(0, 0, .30), (1, 1, -.40), (2, 2, .50)]


def test_scalar_rho_redraws_disjoint_links():
    d = correlation_design(X, Y, rho=.4, partner_fraction=.3)
    i, j, rho = d.links(RNG(1))
    assert d.n_links == 3 and len(set(i)) == len(set(j)) == 3 and set(rho) == {.4}
    assert list(i) != list(d.links(RNG(2))[0])


def test_single_pair_needs_no_partner_fraction():
    assert correlation_design(Normal(), Normal(), rho=.4).n_links == 1


def test_numpy_ids_match_plain_strings():
    d = correlation_design(Normal(features=np.array(["a", "b"])), Y, pairs={("b", "Y2"): .3})
    assert d.links(RNG(0))[0][0] == 1


def test_underlying_scale_attenuates():
    d = correlation_design(Normal(), Normal(), rho=.4, reliability=(.8, .6),
                           effect_scale="underlying")
    assert rank(d.observed_r([0], [0], [.4]))[0] == pytest.approx(.2761, abs=1e-4)


def test_observed_scale_does_not():
    d = correlation_design(Normal(), Normal(), rho=.4, reliability=(.8, .6),
                           effect_scale="observed")
    assert rank(d.observed_r([0], [0], [.4]))[0] == pytest.approx(.4)


def test_reliability_per_feature_follows_the_feature():
    d = correlation_design(Normal(features=2), Normal(), pairs={("X2", "Y1"): .4},
                           reliability=([1, .25], 1), effect_scale="underlying")
    r = d.observed_r([0, 1], [0, 0], [.4, .4])
    assert r[1] == pytest.approx(r[0] / 2)


def test_scale_required_only_when_scales_differ():
    correlation_design(Normal(), Normal(), rho=.4)
    with pytest.raises(ValueError, match="(?s)underlying.*observed"):
        correlation_design(Normal(), Normal(), rho=.4, reliability=(.8, 1))


def test_complete_null():
    assert correlation_design(X, Y, pairs={}).n_links == 0


def test_perfect_correlation_is_allowed():
    d = correlation_design(Normal(), Normal(), rho=-1)
    assert d.observed_r([0], [0], [-1.0])[0] == -1


def test_untested_link_stays_in_population():
    d = correlation_design(X, Y, pairs=THREE, tested_pairs=[("X1", "Y1"), ("X9", "Y9")])
    assert d.family_size == 2 and d.n_links == 3


@pytest.mark.parametrize("kwargs", [
    dict(rho=.4, pairs=THREE), dict(pairs=THREE, partner_fraction=.1),
    dict(rho=0), dict(rho=1.2), dict(rho=np.nan), dict(pairs={("X1", "Y1"): 0}),
    dict(pairs={("X1", "nope"): .3}), dict(rho=.4, partners=0), dict(rho=.4, partners=1.5),
    dict(rho=.4, partners=13), dict(pairs=THREE, partners=2),
    dict(pairs={"X1": .3}),
    dict(rho=.4, partner_fraction=.01), dict(rho=.4, partner_fraction=2),
    dict(rho=.4, tested_pairs=[("X1", "Y1")]), dict(pairs=THREE, tested_pairs=[]),
    dict(pairs=THREE, tested_pairs=[("X1", "Y1")] * 2),
    dict(rho=.9, partner_fraction=.3, reliability=(.5, .5), effect_scale="observed"),
    dict(pairs=THREE, reliability=(0, 1), effect_scale="observed"),
    dict(pairs=THREE, reliability=.8, effect_scale="observed"),
    dict(pairs=THREE, reliability=([.8, .9], 1), effect_scale="observed"),
    dict(pairs=THREE, effect_scale="true"), dict(pairs=THREE, alpha=5),
    dict(pairs=THREE, correction="fdr"), dict(pairs=THREE, dropout=15)])
def test_rejected(kwargs):
    with pytest.raises(ValueError):
        correlation_design(X, Y, **kwargs)
