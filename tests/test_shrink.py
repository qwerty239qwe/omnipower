"""Effects that were picked because they looked strong are too large on average."""

import numpy as np
import pytest
from scipy.stats import norm

import omnipower as op


@pytest.mark.parametrize("z, cutoff", [(1.5, .05), (2.5, .05), (3, 1e-4), (4, 1e-4), (5, 5e-8)])
def test_corrects_picked_effects(z, cutoff):
    """Many studies of one true effect, of which only the significant ones are reported."""
    rng = np.random.default_rng(0)
    truth = np.full(400_000, float(z))
    seen = truth + rng.standard_normal(len(truth))
    p = 2 * norm.sf(np.abs(seen))
    k = np.flatnonzero(p <= cutoff)[:3000]
    fixed = op.shrink_effects(cohens_ds=dict(zip(k, seen[k] / 10)),
                              p_values=dict(zip(k, p[k])), cutoff=cutoff)
    sign = np.sign(seen[k])
    now, was, real = (np.mean(v * sign) for v in (np.array(list(fixed.values())), seen[k] / 10,
                                                  truth[k] / 10))
    assert abs(now - real) < .8 * (was - real)       # near the cutoff it goes a bit too low


def test_scales():
    options = dict(p_values=.01, cutoff=.05)
    up, down = (op.shrink_effects(fold_change=v, **options) for v in (2, .5))
    assert 1 < up < 2 and up == pytest.approx(1 / down)
    assert 0 < op.shrink_effects(rho=.99, **options) < .99
    assert op.shrink_effects(beta=-.4, **options) == pytest.approx(-op.shrink_effects(beta=.4, **options))
    assert op.shrink_effects(beta=.4, p_values=1e-60, cutoff=5e-8) == pytest.approx(.4, rel=1e-3)
    assert op.shrink_effects(beta=.4, p_values=0, cutoff=5e-8) == pytest.approx(.4, rel=1e-3)
    just = op.shrink_effects(beta=.4, p_values=5e-8, cutoff=5e-8)
    assert 0 < just < .25


def test_fits_into_a_plan():
    links = {("rs1", "IL6"): .5, ("rs2", "TNF"): -.4}
    betas = op.shrink_effects(betas=links, p_values={("rs1", "IL6"): 1e-9, ("rs2", "TNF"): 1e-5},
                              cutoff=1e-4)
    assert list(betas) == list(links)
    op.plan_correlation(op.Genotype(.3, ["rs1", "rs2"]), op.Proteomics(.5, ["IL6", "TNF"]), betas=betas)


@pytest.mark.parametrize("options, message", [
    (dict(beta=.4, p_values=.01, cutoff=.001), "cutoff"),
    (dict(beta=.4, p_values=1.2, cutoff=.05), "p_values"),
    (dict(beta=.4, p_values=.01, cutoff=5), "cutoff"),
    (dict(betas={"a": .4}, p_values={"b": .01}, cutoff=.05), "same"),
    (dict(betas={"a": .4}, p_values=.01, cutoff=.05), "same"),
    (dict(p_values=.01, cutoff=.05), "one of"),
    (dict(beta=.4, rho=.4, p_values=.01, cutoff=.05), "one of"),
    (dict(fold_change=-2, p_values=.01, cutoff=.05), "above 0"),
    (dict(rho=1.2, p_values=.01, cutoff=.05), "between -1 and 1"),
])
def test_messages(options, message):
    with pytest.raises(ValueError, match=message):
        op.shrink_effects(**options)
