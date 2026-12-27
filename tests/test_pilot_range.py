"""How far off a plan could be because the pilot is small."""

import json

import numpy as np
import pytest
from scipy.stats import t

import omnipower as op
from omnipower.pilot import level_error, pooled_sd, remove_groups

QUICK = dict(simulations=60)


def people(rng, n, features=40, uneven=.35):
    """Logs where some people are unusual in every feature at once, as in real cohorts."""
    return rng.normal(size=(n, features)) * np.exp(rng.normal(0, uneven, (n, 1))) * np.linspace(.4, .9, features)


def plan(n, seed=0, **more):
    table = np.exp(people(np.random.default_rng(seed), n))
    return op.plan_comparison(op.LogNormal.from_pilot(table), fold_change=2.5, changed_fraction=.1, **more)


def test_leaves_out_each_person_in_turn():
    logs = people(np.random.default_rng(0), 14)
    index = np.repeat([0, 1, 2], [2, 5, 7])
    levels = []
    for i in range(14):
        rest, own = np.delete(logs, i, 0), np.delete(index, i)
        # One person says nothing about variation within their group, so df falls by one everywhere.
        squares = remove_groups(rest, own)**2
        levels.append(np.log(squares.sum(0) / 10).mean())
    slow = np.sqrt(13 / 14 * np.sum((levels - np.mean(levels))**2))
    assert level_error(remove_groups(logs, index), index) == pytest.approx(slow)


@pytest.mark.parametrize("uneven", [0, .35])
def test_error_is_as_large_as_pilots_really_differ(uneven):
    level, error, index = [], [], np.zeros(20, int)
    for seed in range(300):
        logs = remove_groups(people(np.random.default_rng(seed), 20, uneven=uneven), index)
        level.append(np.log(pooled_sd(logs, index)**2).mean())
        error.append(level_error(logs, index))
    assert np.sqrt(np.mean(np.square(error))) == pytest.approx(np.std(level), rel=.2)


def test_feature_that_only_one_person_varies_in_does_not_break_it():
    logs = people(np.random.default_rng(0), 10)
    logs[1:, 0] = 1.
    assert np.isfinite(level_error(remove_groups(logs, np.zeros(10, int)), np.zeros(10, int)))


def test_range_holds_the_estimate_and_narrows_with_a_larger_pilot():
    small, large = (plan(n).estimate_power(12, **QUICK) for n in (10, 200))
    for r in (small, large):
        low, high = r.power_range
        assert 0 <= low <= r.power <= high <= 1
        assert "doubt from the pilot: power could be" in str(r)
    width = [np.diff(r.power_range)[0] for r in (small, large)]
    assert width[0] > 2 * width[1] > 0


def test_limits_are_plans_with_more_or_less_variation():
    study = plan(20)
    data = study.design.data
    factor = np.exp(t.ppf(.975, 19) * data.doubt)
    np.testing.assert_allclose(np.log1p(data.at_limit(1).cv**2), factor * np.log1p(data.cv**2))
    np.testing.assert_allclose(np.log1p(data.at_limit(-1).cv**2), np.log1p(data.cv**2) / factor)
    assert data.at_limit(1).pilot[3] == pytest.approx(factor * data.pilot[3])


def test_sample_size_has_a_range_too():
    r = plan(20).estimate_sample_size(**QUICK)
    low, high = r.n_range
    assert low < r.n < high
    assert f"the n needed, {low} to {high}" in str(r)
    assert r.power_range[0] < .8 < r.power_range[1]
    saved = json.loads(json.dumps(r.to_dict(), allow_nan=False))
    assert saved["n_range"] == [low, high] and saved["power_range"] == list(r.power_range)


def test_upper_end_may_be_out_of_reach():
    study = plan(20)
    n = study.estimate_sample_size(**QUICK).n
    r = study.estimate_sample_size(max_n=n + 1, **QUICK)
    assert r.n_range[1] is None and f"the n needed, {r.n_range[0]} or more" in str(r)


def test_curve_and_detectable_effect():
    curve = plan(20).estimate_power_curve([8, 16], **QUICK)
    for row, r in zip(curve.rows(), curve.results):
        assert (row["pilot_low"], row["pilot_high"]) == r.power_range
    table = np.exp(people(np.random.default_rng(0), 20))
    r = op.plan_comparison(op.LogNormal.from_pilot(table)).estimate_detectable_effect(12, **QUICK)
    assert r.power_range[0] <= r.power <= r.power_range[1] and r.n_range is None


@pytest.mark.parametrize("kind", ["Counts", "Microbiome", "SingleCell", "pairs", "missing"])
def test_every_kind_of_pilot_of_amounts(kind):
    rng = np.random.default_rng(0)
    logs, paired = people(rng, 24), False
    group = np.repeat(["a", "b"], 12)
    if kind in ("Counts", "Microbiome"):
        counts = rng.poisson(np.exp(logs + 5))
        layer = getattr(op, kind).from_pilot(counts, groups=group, control="b", depth=np.ones(24))
    elif kind == "SingleCell":
        cells = rng.poisson(np.exp(np.repeat(logs, 20, axis=0)))
        layer = op.SingleCell.from_pilot(cells, donor=np.repeat(np.arange(24), 20), depth=np.ones(480))
    elif kind == "pairs":
        layer = op.LogNormal.from_pilot(np.exp(logs), groups=group, person=np.tile(np.arange(12), 2))
        paired = True
    else:
        table = np.exp(logs)
        table[table < np.quantile(table, .1, axis=0)] = np.nan
        layer = op.LogNormal.from_pilot(table)
    r = op.plan_comparison(layer, paired=paired, fold_change=2.5).estimate_power(10, **QUICK)
    assert r.power_range[0] < r.power < r.power_range[1]


def test_none_where_the_spread_does_not_matter():
    logs = people(np.random.default_rng(0), 20)
    pilot, normal = op.LogNormal.from_pilot(np.exp(logs)), op.Normal.from_pilot(logs)
    yes_no = op.Binary.from_pilot(np.tile([[0, 1], [1, 0]], (10, 1)))
    for r in (op.plan_comparison(op.LogNormal(.5, 20), fold_change=2).estimate_power(10, **QUICK),
              op.plan_comparison(normal, cohens_d=1.5).estimate_power(10, **QUICK),
              op.plan_comparison(yes_no, odds_ratio=9, changed_fraction=.5).estimate_power(10, **QUICK),
              op.plan_correlation(op.Normal(), pilot, rho=.5).estimate_power(30, **QUICK)):
        assert r.power_range is None and r.n_range is None and "power_range" in r.unavailable
        assert "doubt from the pilot" not in str(r)
