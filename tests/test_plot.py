import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest

import omnipower as op

PROTEIN = op.Proteomics(cv=0.6)


def curve_of(n=(20, 30, 40), data=PROTEIN, method="formula", simulations=50, cutoffs=None, **plan):
    study = op.plan_comparison(data, **({"fold_change": 1.5} | plan))
    return study.estimate_power_curve(n, method=method, simulations=simulations, cutoffs=cutoffs)


def drawn(ax):
    """The curves, without the dashed line."""
    return [c[0] for c in ax.containers]


def dashed(ax):
    return [line.get_ydata()[0] for line in ax.lines if line.get_linestyle() == "--"]


def legend(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()] if ax.get_legend() else []


def test_draws_the_power_at_every_size():
    curve = curve_of()
    ax = curve.plot()
    line, = drawn(ax)
    assert list(line.get_xdata()) == [20, 30, 40]
    assert list(line.get_ydata()) == [r.power for r in curve.results]
    assert dashed(ax) == [0.8]
    assert "Power" in ax.get_ylabel() and not legend(ax)


def test_bars_show_the_luck_of_the_simulation():
    curve = curve_of(method="simulation")
    bars = curve.plot().containers[0][2][0].get_segments()
    assert np.allclose([bar[:, 1] for bar in bars], [r.at().power_ci for r in curve.results])
    assert not curve_of().plot(ax=plt.figure().subplots()).containers[0].has_yerr


def test_power_moves_or_removes_the_dashed_line():
    figure = plt.figure().subplots(1, 2)
    assert dashed(curve_of().plot(figure[0], power=0.9)) == [0.9]
    assert dashed(curve_of().plot(figure[1], power=None)) == []
    with pytest.raises(ValueError, match="between 0 and 1"):
        curve_of().plot(power=80)


def test_more_curves_join_the_same_chart():
    axes = {curve_of(fold_change=fold).plot(label=f"{fold}-fold") for fold in (1.5, 2)}
    ax, = axes
    assert legend(ax) == ["1.5-fold", "2-fold"]
    first, second = drawn(ax)
    assert first.get_marker() != second.get_marker() and first.get_color() != second.get_color()


def test_draws_into_a_given_chart():
    left, right = plt.figure().subplots(1, 2)
    assert curve_of().plot(ax=left) is left
    assert drawn(left) and not drawn(right)


def test_matplotlib_options_pass_through():
    line, = drawn(curve_of().plot(color="black", marker="x", linestyle=":", linewidth=3))
    assert (line.get_color(), line.get_marker(), line.get_linestyle(), line.get_linewidth()) == ("black", "x", ":", 3)


def test_a_pilot_shows_what_it_leaves_open():
    people = np.random.default_rng(1).lognormal(sigma=.5, size=(12, 20))
    curve = curve_of((10, 20), op.Proteomics.from_pilot(people), "simulation", 20)
    ax = curve.plot(label="ours")
    band = ax.collections[-1].get_paths()[0].vertices[:, 1]
    assert np.isclose([band.min(), band.max()], [curve.results[0].power_range[0], curve.results[1].power_range[1]]).all()
    assert legend(ax) == ["Pilot uncertainty", "ours"]
    curve.plot(label="again")
    assert legend(ax).count("Pilot uncertainty") == 1


def test_one_line_per_cutoff():
    links = {("X1", "Y1"): 0.3, ("X2", "Y2"): 0.6}
    study = op.plan_correlation(op.Normal(features=5), op.Normal(features=5), pairs=links)
    curve = study.estimate_power_curve([30, 60], cutoffs=[0.3, 0.5, 0.9], simulations=50)
    ax = curve.plot(label="blood")      # nothing reaches 0.9, so its power is undefined
    assert legend(ax) == ["blood, |rho| >= 0.3", "blood, |rho| >= 0.5", "blood, |rho| >= 0.9"]
    assert list(drawn(ax)[1].get_ydata()) == [r.at(0.5).power for r in curve.results]
    assert ax.get_xlabel() == "Participants with both measurements"


@pytest.mark.parametrize("plan, label", [
    ({}, "Participants per group"),
    ({"ratio": 2}, "Cases (plus 2 controls each)"),
    ({"n_controls": 100}, "Cases (plus 100 controls)"),
    ({"paired": True, "within_person": 0.5}, "Pairs"),
    ({"paired": True, "within_person": 0.5, "control_arm": True}, "Participants per group"),
    ({"paired": True, "within_person": 0.5, "control_arm": True, "ratio": 2}, "Treated participants (plus 2 controls each)")])
def test_says_what_the_sizes_count(plan, label):
    assert curve_of(**plan).plot().get_xlabel() == label


def test_curves_that_count_differently_say_so():
    curve_of().plot()
    curve_of(paired=True, within_person=0.5).plot()
    assert curve_of().plot().get_xlabel() == "Participants per group or pairs"


def test_says_how_to_get_matplotlib(monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match="pip install matplotlib"):
        curve_of().plot()
