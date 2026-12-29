"""Layers named after the data."""

import numpy as np
import pytest

import omnipower as op


@pytest.mark.parametrize("name, base, options", [
    ("RNASeq", op.Counts, dict(mean=200, dispersion=.15)),
    ("Metabolomics", op.LogNormal, dict(cv=.6)), ("Proteomics", op.LogNormal, dict(cv=.6))])
def test_same_answers_as_the_distribution(name, base, options):
    a, b = (op.plan_comparison(layer(**options), fold_change=2).estimate_power(8, simulations=200)
            for layer in (getattr(op, name), base))
    assert (a.power, a.p_any_rejection) == (b.power, b.p_any_rejection)


def test_microbiome_is_log_normal_with_the_given_mean_and_spread():
    rng = np.random.default_rng(0)
    layer = op.Microbiome(mean=1000, log_sd=.8)
    x = layer.draw(400_000, rng, rng, 1.0)
    assert x.mean() == pytest.approx(1000, rel=.01)
    logs = np.log(x + .5)
    assert logs.std() == pytest.approx(.8, rel=.01)
    assert abs(((logs - logs.mean())**3).mean() / logs.std()**3) < .05      # a gamma: about -0.9


def test_microbiome_formula_is_an_error():
    with pytest.raises(ValueError, match="simulation"):
        op.plan_comparison(op.Microbiome(1000, 1.5), fold_change=2).estimate_power(
            20, method="formula")


def test_microbiome_checks_its_spread():
    with pytest.raises(ValueError, match="log_sd"):
        op.Microbiome(1000, 0)
    with pytest.raises(TypeError, match="dispersion"):     # it would give far too small studies
        op.Microbiome(mean=1000, dispersion=2)


@pytest.mark.parametrize("name", ["RNASeq", "Microbiome", "Metabolomics", "Proteomics"])
def test_pilots_and_messages_use_the_name(name):
    kind = getattr(op, name)
    counts = issubclass(kind, op.Counts)
    table = np.random.default_rng(0).negative_binomial(3, .05, (20, 12)) + 1
    layer = kind.from_pilot(table)
    assert type(layer) is kind
    assert op.plan_comparison(layer, fold_change=3).estimate_power(10, simulations=5).power >= 0
    with pytest.raises(ValueError, match=f"{name} requires"):
        kind.from_pilot(table / 7 if counts else table * 0)
    with pytest.raises(ValueError, match=f"{name} data needs fold_change"):
        op.plan_comparison(layer, cohens_d=1)
