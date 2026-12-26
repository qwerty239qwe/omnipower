"""Before and after, in a treated and a control arm."""

import numpy as np
import pytest

import omnipower as op

compare = op.plan_comparison
ARM = dict(paired=True, control_arm=True)


@pytest.mark.parametrize("within, n", [(.5, 64), (.8, 26), (0, 127)])
def test_sample_size(within, n):
    """Changes have SD sqrt(2 * (1 - r)); power.t.test(delta=.5, sd=1) gives 63.77 at r = .5,
    sd=sqrt(.4) 26.11 (27), and sd=sqrt(2) 126.5."""
    r = compare(op.Normal(), cohens_d=.5, within_person=within, **ARM).estimate_sample_size(
        method="formula")
    assert abs(r.n - n) <= 1 and r.n_controls == r.n and r.n_total == 2 * r.n


@pytest.mark.parametrize("layer, effect", [
    (op.LogNormal(.6), dict(fold_change=1.5)), (op.Normal(), dict(cohens_d=-.7))])
def test_formula_agrees_with_simulation(layer, effect):
    s = compare(layer, within_person=.6, ratio=2, **ARM, **effect)
    assert s.estimate_power(15, simulations=4000).power == pytest.approx(
        s.estimate_power(15, method="formula").power, abs=.03)


def test_what_a_custom_test_sees():
    seen = {}

    def test(treated, controls):
        seen.update(a=np.log(treated["F1"]), b=np.log(controls["F1"]))
        return {"F1": 1}
    compare(op.Metabolomics(.6), fold_change=2, within_person=.7, ratio=.5, test=test, **ARM
            ).estimate_power(40_000, simulations=1)
    assert seen["a"].shape == (40_000, 2) and seen["b"].shape == (20_000, 2)    # before, after
    assert np.diff(seen["a"].mean(0))[0] == pytest.approx(np.log(2), abs=.02)
    assert np.diff(seen["b"].mean(0))[0] == pytest.approx(0, abs=.02)
    assert np.corrcoef(seen["b"].T)[0, 1] == pytest.approx(.7, abs=.02)


def test_many_features_and_text():
    layer = op.RNASeq(200, np.r_[[.1] * 50, [.4] * 50])
    r = compare(layer, fold_change=2, changed_fraction=.1, within_person=.5, dropout=.2, **ARM
                ).estimate_power(20, simulations=300)
    assert r.fdr < .08 and r.power > .5
    assert r.n_recruited == {"cases": 25, "controls": 25}
    assert "20 treated and 20 controls, each measured twice" in str(r)
    assert "limma" in str(r) and "changes" in str(r)


def test_paired_pilot_is_enough():
    rng = np.random.default_rng(0)
    who = rng.normal(size=(30, 5))
    table = np.exp(np.vstack([who + .4 * rng.normal(size=who.shape) for _ in range(2)]))
    layer = op.Metabolomics.from_pilot(table, groups=[0] * 30 + [1] * 30, person=[*range(30)] * 2)
    s = compare(layer, fold_changes={"F1": 1.8}, **ARM)
    assert s.estimate_power(20, simulations=100).power > .5


def test_messages():
    with pytest.raises(ValueError, match="paired=True"):
        compare(op.Normal(), cohens_d=1, control_arm=True)
    with pytest.raises(ValueError, match="simulation"):
        compare(op.RNASeq(50, .2), fold_change=2, within_person=.5, **ARM).estimate_power(
            20, method="formula")
