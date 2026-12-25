import pytest

import omnipower as op

X, Y = op.Normal(features=12), op.Normal(features=10)
THREE = {("X1", "Y1"): .30, ("X2", "Y2"): -.40, ("X3", "Y3"): .50}
one = op.plan_correlation(op.Normal(), op.Normal(), rho=.4)
open_ended = op.plan_correlation(op.Normal(), op.Normal())


def test_formula_sample_size():
    r = one.estimate_sample_size(method="formula")
    assert 46 <= r.n <= 51 and r.confirmed is None and r.method == "formula"
    assert one.estimate_power(r.n - 1, method="formula").power < .8 <= r.power


@pytest.mark.parametrize("n", [30, 50, 80])
def test_engines_agree(n):
    sim = one.estimate_power(n, simulations=3000).power
    assert one.estimate_power(n, method="formula").power == pytest.approx(sim, abs=.04)


def test_engines_agree_when_partners_and_reliability_vary():
    s = op.plan_correlation(op.Normal(features=4), op.Normal(features=2), rho=.5,
                            partner_fraction=.5, reliability=([1, .9, .4, .2], 1),
                            effect_scale="underlying", correction=None)
    sim = s.estimate_power(50, simulations=3000).power
    assert s.estimate_power(50, method="formula").power == pytest.approx(sim, abs=.04)


def test_bonferroni_family():
    s = op.plan_correlation(X, Y, pairs=THREE, correction="bonferroni")
    sim = s.estimate_power(100, cutoffs=[.40]).power
    r = s.estimate_power(100, cutoffs=[.40], method="formula")
    assert r.power == pytest.approx(sim, abs=.04)
    assert r.fdr is None and "fdr" in r.unavailable
    assert "formula" in str(r)


@pytest.mark.parametrize("kwargs", [
    dict(correction="bh"), dict(correction="holm"), dict(correction=lambda p: p),
    dict(correction=None, test=lambda x, y, pairs: {})])
def test_no_formula_is_an_error(kwargs):
    with pytest.raises(ValueError, match="simulation"):
        op.plan_correlation(X, Y, pairs=THREE, **kwargs).estimate_power(100, method="formula")


def test_detectable_effect_inverts_sample_size():
    r = open_ended.estimate_detectable_effect(50, method="formula")
    assert r.effect == pytest.approx(.4, abs=.015) and r.power >= .8
    r = open_ended.estimate_detectable_effect(50, direction="down")
    assert r.effect == pytest.approx(-.4, abs=.03)


@pytest.mark.parametrize("s", [one, op.plan_correlation(X, Y, pairs=THREE)])
def test_detectable_effect_refuses_a_given_effect(s):
    with pytest.raises(ValueError, match="without"):
        s.estimate_detectable_effect(50)


@pytest.mark.parametrize("scale", ["underlying", "observed"])
def test_nothing_detectable(scale):
    s = op.plan_correlation(op.Normal(), op.Normal(), reliability=(.1, .1), effect_scale=scale)
    with pytest.raises(ValueError, match="even"):
        s.estimate_detectable_effect(10, simulations=200)


def test_bad_direction():
    with pytest.raises(ValueError, match="direction"):
        open_ended.estimate_detectable_effect(50, direction="left")
