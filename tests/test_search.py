from dataclasses import replace

import pytest

import omnipower as op
from omnipower import study as study_module

X, Y = op.Normal(features=12), op.Normal(features=10)
THREE = {("X1", "Y1"): .30, ("X2", "Y2"): -.40, ("X3", "Y3"): .50}
study = op.plan_correlation(X, Y, pairs=THREE)
one = op.plan_correlation(op.Normal(), op.Normal(), rho=.4)


def test_single_pair_sample_size():
    r = one.estimate_sample_size()
    assert 44 <= r.n <= 57          # Fisher z gives about 50
    assert r.crossing.n == r.n and r.crossing.power >= .8
    assert r.power != r.crossing.power and len(r.tried) > 2   # fresh confirmation


def test_noise_needs_about_twice_as_many():
    r = op.plan_correlation(op.Normal(), op.Normal(), rho=.4, reliability=(.8, .6),
                            effect_scale="underlying").estimate_sample_size()
    assert 92 <= r.n <= 118         # Fisher z gives about 104


def test_missed_confirmation_is_flagged(monkeypatch):
    real, confirmations = study_module.simulate, []

    def fake(design, n, cutoffs, simulations, seed, confirm=False, target=None):
        r = real(design, n, cutoffs, simulations, seed, confirm, target)
        if confirm:
            confirmations.append(n)
            r = replace(r, by_cutoff={c: replace(v, power=.75) for c, v in r.by_cutoff.items()})
        return r

    monkeypatch.setattr(study_module, "simulate", fake)
    r = one.estimate_sample_size(simulations=200)
    assert r.confirmed is False and r.power == .75 and r.crossing.power >= .8
    assert confirmations == [r.n] and any("confirmation" in note for note in r.notes)


def test_unreachable():
    with pytest.raises(ValueError, match="max_n"):
        op.plan_correlation(op.Normal(), op.Normal(), rho=.05).estimate_sample_size(max_n=50)


@pytest.mark.parametrize("pairs, cutoff", [({}, None), (THREE, .9)])
def test_no_targets_fails_before_searching(monkeypatch, pairs, cutoff):
    monkeypatch.setattr(study_module, "simulate", lambda *a, **k: pytest.fail("searched"))
    with pytest.raises(ValueError, match="no true association"):
        op.plan_correlation(X, Y, pairs=pairs).estimate_sample_size(cutoff=cutoff)


def test_percent_is_rejected():
    with pytest.raises(ValueError, match="0.8"):
        study.estimate_sample_size(power=80)


def test_curve():
    c = study.estimate_power_curve([25, 50, 75, 100], cutoffs=[.30, .40], simulations=300)
    assert c.first_crossing(cutoff=.40) == 100 and c.first_crossing(cutoff=.30) is None
    assert len(c.rows()) == 8
    assert c.results[3] == study.estimate_power(100, cutoffs=[.30, .40], simulations=300)


def test_curve_sorts_n_and_rejects_empty():
    c = one.estimate_power_curve([80, 20], simulations=100)
    assert [r.n for r in c.results] == [20, 80] and c.first_crossing() == 80
    with pytest.raises(ValueError):
        one.estimate_power_curve([])
