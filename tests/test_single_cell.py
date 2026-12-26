"""One cell type, summed per donor: people are the sample size, not cells."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import omnipower as op

RNG = np.random.default_rng


def cells_table(donors=12, cells=60, groups=1, change=1.0, dispersion=.1, cell_dispersion=.6, p=60):
    rng = RNG(3)
    mean = np.exp(rng.normal(0, .7, p))
    who, group, rows = [], [], []
    for d in range(donors):
        own = mean * rng.gamma(1 / dispersion, dispersion, p)
        for g in range(groups):
            n = int(rng.integers(cells // 2, cells * 3 // 2))
            visit = own * rng.gamma(1 / .05, .05, p) * np.where(g, change, 1)
            rows.append(rng.poisson(visit * rng.gamma(1 / cell_dispersion, cell_dispersion, (n, p))))
            who += [f"d{d}"] * n
            group += [g] * n
    return np.vstack(rows), np.array(who), np.array(group), mean


def test_same_as_counts_of_whole_donors():
    one = op.SingleCell(mean=.5, dispersion=.1, cells=100, cell_dispersion=.8)
    same = op.Counts(mean=50, dispersion=.108)
    powers = [op.plan_comparison(v, fold_change=1.6).estimate_power(12, simulations=300).power
              for v in (one, same)]
    assert powers[0] == powers[1]
    assert op.plan_comparison(one, fold_change=1.6).estimate_power(12, method="formula").power > .5


def test_more_cells_help_only_so_far():
    def power(cells, n=10):
        layer = op.SingleCell(mean=.1, dispersion=.2, cells=cells)
        return op.plan_comparison(layer, fold_change=2).estimate_power(n, simulations=600).power
    few, many, very_many = power(20), power(500), power(50_000)
    assert few + .2 < many and abs(very_many - many) < .1
    assert power(500, 20) > very_many + .08


def test_text_names_donors_and_cells():
    r = op.plan_comparison(op.SingleCell(.5, .1, cells=80), fold_change=2).estimate_power(
        10, simulations=20)
    assert "donors" in str(r) and "80 cells" in str(r)


@pytest.mark.parametrize("kind", [pd.DataFrame, sparse.csr_matrix, np.asarray])
def test_pilot_recovers_the_parts(kind):
    y, who, _, mean = cells_table(donors=60)
    layer = op.SingleCell.from_pilot(kind(y), donor=who)
    np.testing.assert_allclose(np.median(layer.cell_dispersion), .6, atol=.12)
    np.testing.assert_allclose(np.median(layer.log_var - layer.extra), .15, atol=.05)
    cells = len(y) / 60
    np.testing.assert_allclose(np.median(layer.mean / mean / cells), 1, atol=.1)


def test_pilot_planned_with_other_numbers_of_cells():
    y, who, _, _ = cells_table(donors=40, cells=20)
    few, many = (op.SingleCell.from_pilot(y, donor=who, cells=c) for c in (20, 200))
    np.testing.assert_allclose(many.mean, few.mean * 10)
    np.testing.assert_allclose(many.extra, few.extra / 10)
    truth = op.SingleCell.from_pilot(*cells_table(donors=40, cells=200)[:2])
    assert np.median(many.log_var) == pytest.approx(np.median(truth.log_var), rel=.35)


def test_donors_in_both_groups_become_pairs():
    y, who, group, _ = cells_table(donors=20, groups=2)
    layer = op.SingleCell.from_pilot(y, donor=who, groups=group, control=0)
    assert .3 < np.median(layer.within) < .8
    r = op.plan_comparison(layer, fold_change=2, paired=True).estimate_power(10, simulations=50)
    assert r.power > .5
    mixed = np.where(who == "d0", 0, group)
    with pytest.raises(ValueError, match="d0"):
        op.SingleCell.from_pilot(y, donor=who, groups=mixed)


def test_within_person_covers_donors_only():
    """The cells sampled at each visit are different ones."""
    seen = []
    layer = op.SingleCell(mean=1000, dispersion=.05, cells=10, cell_dispersion=.5)
    op.plan_comparison(layer, fold_changes={}, paired=True, within_person=.8, test=lambda a, b: (
        seen.append(np.corrcoef(np.log(a["F1"]), np.log(b["F1"]))[0, 1])) or {"F1": 1}
                       ).estimate_power(20_000, simulations=1)
    assert seen[0] == pytest.approx(.4, abs=.02)


@pytest.mark.parametrize("call, message", [
    (lambda: op.SingleCell(1, .1, cells=0), "cells"),
    (lambda: op.SingleCell(1, .1, cells=50, cell_dispersion=-1), "cell_dispersion"),
    (lambda: op.SingleCell.from_pilot(np.ones((40, 12)), donor=["a"] * 39), "donor"),
    (lambda: op.SingleCell.from_pilot(np.ones((40, 12)) / 2, donor=np.repeat(range(8), 5)), "raw"),
    (lambda: op.SingleCell.from_pilot(np.ones((8, 12)), donor=range(8)), "at least 2 cells"),
])
def test_messages(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_uneven_numbers_of_cells():
    """Donors with few cells cost more than those with many bring."""
    even, uneven = op.SingleCell(1, .1, 40), op.SingleCell(1, .1, [25, 100])
    np.testing.assert_allclose([uneven.cells, uneven.mean[0]], [even.cells, even.mean[0]])
    with pytest.raises(ValueError, match="cells"):
        op.SingleCell(1, .1, [])
    rng = np.random.default_rng(0)
    cells = np.tile([25, 100], 20)
    who = np.repeat(np.arange(40), cells)
    y = rng.poisson(rng.gamma(2, 1, (len(who), 30)))        # cell_dispersion 0.5, donors alike
    learned = op.SingleCell.from_pilot(y, donor=who)
    assert learned.cells == pytest.approx(40)
    planned = op.SingleCell.from_pilot(y, donor=who, cells=100)
    assert planned.extra.mean() == pytest.approx(.5 / 100, rel=.2)
    assert planned.mean.mean() == pytest.approx(200, rel=.05)
