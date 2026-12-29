"""Problems found by the independent review of pilots, counts and shared partners."""

import warnings

import numpy as np
import pandas as pd
import pytest

from omnipower import Counts, LogNormal, Normal, plan_correlation

RNG = np.random.default_rng


def factor_pilot(p=40, mixed=True, noise=.3, seed=0):
    """One strong factor behind every feature."""
    rng = RNG(seed)
    signs = rng.choice([-1, 1], p) if mixed else np.ones(p)
    return Normal.from_pilot(rng.standard_normal((200, 1)) * signs
                             + noise * rng.standard_normal((200, p)))


def side_effects(study):
    _, effect, chosen = study.design.truth(RNG(0))
    return np.sort(np.abs(effect[~chosen & (effect != 0)]))


@pytest.mark.parametrize("layers", [(factor_pilot(6), Normal(features=4)),
                                    (factor_pilot(6), factor_pilot(9, seed=1))])
def test_argument_order_does_not_change_the_biology(layers):
    x, y = layers
    a = side_effects(plan_correlation(x, y, pairs={("X1", "Y1"): .4}))
    b = side_effects(plan_correlation(y, x, pairs={("X1", "Y1"): .4}))
    assert len(a) and a == pytest.approx(b)


def test_the_workable_direction_is_used():
    pairs = {(f"X{i}", f"Y{j}"): .4 for i in (1, 2) for j in (1, 2)}
    pilot = factor_pilot(2, mixed=False)
    z = RNG(0).standard_normal((300, 1)) * [1, -1] + .3 * RNG(1).standard_normal((300, 2))
    opposed = Normal.from_pilot(z)      # its two features cannot drive the same partner
    plan_correlation(opposed, Normal(features=2), pairs=pairs)
    plan_correlation(Normal(features=2), opposed, pairs=pairs)
    with pytest.raises(ValueError, match="not jointly possible"):
        plan_correlation(opposed, opposed, pairs={k: .6 for k in pairs})
    plan_correlation(pilot, pilot, pairs=pairs)


def test_mostly_impossible_placements_are_refused_when_planning():
    pilot = factor_pilot()
    refused = 0
    for rho in (.3, .4, .5, .6, .7):
        try:
            study = plan_correlation(pilot, factor_pilot(seed=5), rho=rho, partner_fraction=.5,
                                     partners=4)
        except ValueError as error:
            assert "not jointly possible" in str(error)
            refused += 1
        else:
            study.estimate_power(30, simulations=100)       # never crashes later
    assert refused


def test_noise_does_not_make_impossible_links_possible():
    pairs = {(f"X{i}", f"Y{j}"): .6 for i in range(1, 5) for j in range(1, 5)}
    for scale, rho in (("underlying", .6), ("observed", .3)):
        with pytest.raises(ValueError, match="not jointly possible"):
            plan_correlation(Normal(features=4), Normal(features=4), effect_scale=scale,
                             pairs=dict.fromkeys(pairs, rho), reliability=(.5, .5))


def test_detectable_effect_with_shared_partners():
    study = plan_correlation(Normal(features=30), Normal(features=40), partner_fraction=.5,
                             partners=5)
    assert .1 < study.estimate_detectable_effect(200, simulations=30).effect < .4


def test_labels_must_be_in_the_same_order_as_the_table():
    ids = [f"s{i}" for i in range(12)]
    table = pd.DataFrame(np.exp(RNG(0).standard_normal((12, 12))), index=ids)
    groups = pd.Series(["a", "b"] * 6, index=ids)
    LogNormal.from_pilot(table, groups=groups)
    LogNormal.from_pilot(table, groups=groups.to_numpy())
    with pytest.raises(ValueError, match="groups.*same order"):
        LogNormal.from_pilot(table, groups=groups.sort_values())
    counts = (table * 100).round()
    with pytest.raises(ValueError, match="depth.*same order"):
        Counts.from_pilot(counts, depth=counts.sum(axis=1).sort_values())


def test_missing_group_labels():
    with pytest.raises(ValueError, match="groups has missing labels"):
        Normal.from_pilot(RNG(0).standard_normal((12, 2)), groups=["a", "b", None] * 4)


def test_few_count_columns_need_a_depth():
    y = RNG(0).negative_binomial(2, .04, (50, 1))
    with pytest.raises(ValueError, match="depth"):
        Counts.from_pilot(y)
    assert .3 < Counts.from_pilot(y, depth=np.ones(50)).dispersion[0] < .8


def test_count_column_without_variation_is_named():
    y = RNG(0).poisson(20, (20, 12))
    y[:, 4] = 7
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="no variation.*number 5"):
            Counts.from_pilot(y, depth=np.ones(20))


def test_no_variation_within_groups():
    table = np.exp(RNG(0).standard_normal((12, 3)))
    table[:, 1] = np.repeat([1, 2], 6)
    with pytest.raises(ValueError, match="within.*number 2"):
        LogNormal.from_pilot(table, groups=np.repeat(["a", "b"], 6))


def test_dispersion_with_unbalanced_groups():
    rng, groups = RNG(0), np.repeat([0, 1], [5, 35])
    mean = np.where(groups == 0, 250, 50)[:, None]
    y = rng.poisson(rng.gamma(2, mean / 2, (40, 3000)))
    assert Counts.from_pilot(y, groups=groups, depth=np.ones(40)).dispersion.mean() > .43
