"""Variants against another layer, tested by linear regression on the number of copies."""

import numpy as np
import pytest
from scipy.stats import linregress

import omnipower as op

G = op.Genotype


def test_drawn_genotypes():
    g = G(maf=[.05, .3, .5])
    x = g.sample(g.normals(200_000, np.random.default_rng(0)))
    assert set(np.unique(x)) == {0, 1, 2}
    np.testing.assert_allclose(x.mean(0) / 2, [.05, .3, .5], atol=.003)
    np.testing.assert_allclose((x == 2).mean(0), [.0025, .09, .25], atol=.003)


@pytest.mark.parametrize("trait", [op.Normal(), op.Proteomics(.5), op.RNASeq(5000, .3)])
def test_beta_is_the_effect_per_copy_in_sds(trait):
    seen = []

    def test(x, y, pairs):
        v = y["Y1"]
        seen.append(linregress(x["X1"], np.log(v + .5) if trait.counts else np.log(v)
                               if isinstance(trait, op.LogNormal) else v))
        return {pairs[0]: 1}
    op.plan_correlation(G(.2), trait, beta=.4, test=test,
                        effect_scale="underlying" if trait.counts else None).estimate_power(
        100_000, simulations=1)
    sd = 1 if isinstance(trait, op.Normal) else np.sqrt(np.log1p(.25)) if not trait.counts else None
    if sd:
        assert seen[0].slope / sd == pytest.approx(.4, abs=.02)
    assert seen[0].rvalue == pytest.approx(.4 * np.sqrt(.32), abs=.02)


def test_built_in_test_is_linear_regression():
    s = op.plan_correlation(G(.3, 4), op.Proteomics(.5, 3), beta=.5, partner_fraction=1,
                            correction=None)
    mine = op.plan_correlation(G(.3, 4), op.Proteomics(.5, 3), beta=.5, partner_fraction=1,
                               correction=None, test=lambda x, y, pairs: {
                                   (a, b): linregress(x[a], np.log(y[b])).pvalue for a, b in pairs})
    a, b = (v.estimate_power(60, simulations=100) for v in (s, mine))
    assert (a.power, a.fdr) == (b.power, b.fdr)


@pytest.mark.parametrize("maf, beta, n", [(.3, .4, 100), (.05, .8, 120), (.5, -.3, 150)])
def test_formula_agrees_with_simulation(maf, beta, n):
    s = op.plan_correlation(G(maf), op.Normal(), beta=beta)
    assert s.estimate_power(n, simulations=4000).power == pytest.approx(
        s.estimate_power(n, method="formula").power, abs=.03)


def test_genome_wide_sample_size():
    """beta 0.2 at maf 0.3 explains 1.68% of the variance; 5e-8 needs about 39.6 / 0.0171."""
    s = op.plan_correlation(G(.3), op.Normal(), beta=.2, alpha=5e-8)
    r = s.estimate_sample_size(method="formula")
    assert 2280 <= r.n <= 2360
    assert "beta = 0.2" in str(r)
    many = op.plan_correlation(G(.3, 1_000_000), op.Normal(), beta=.2, correction="bonferroni")
    assert many.estimate_sample_size(method="formula").n == r.n


def test_named_betas_and_null():
    g = G(maf=[.1, .4], features=["rs1", "rs2"])
    s = op.plan_correlation(g, op.Proteomics(.5, ["IL6", "TNF"]), betas={("rs2", "IL6"): .8})
    r = s.estimate_power(100, simulations=200)
    assert r.power > .95 and r.fdr < .1
    null = op.plan_correlation(G(.3, 20), op.Normal(features=10), betas={})
    assert null.estimate_power(50, simulations=600).fwer < .08


def test_detectable_beta():
    s = op.plan_correlation(G(.25), op.Normal())
    r = s.estimate_detectable_effect(200, method="formula")
    assert r.effect == pytest.approx(.2 / np.sqrt(.375), abs=.03) and "beta" in str(r)


def test_pilot():
    table = np.random.default_rng(0).binomial(2, [.2, .7], (500, 2))
    np.testing.assert_allclose(G.from_pilot(table).maf, [.2, .3], atol=.04)
    with pytest.raises(ValueError, match="0, 1 or 2"):
        G.from_pilot(table + 1)
    with pytest.raises(ValueError, match="same genotype"):
        G.from_pilot(table * 0)


@pytest.mark.parametrize("call, message", [
    (lambda: G(.6), "maf"), (lambda: G(0), "maf"),
    (lambda: op.plan_correlation(op.Normal(), G(.3), beta=.3), "first"),
    (lambda: op.plan_correlation(op.Normal(), op.Normal(), beta=.3), "Genotype"),
    (lambda: op.plan_correlation(G(.3), op.Normal(), beta=.3, rho=.2), "one"),
    (lambda: op.plan_correlation(G(.3), op.Normal(), beta=2), "variance"),
    (lambda: op.plan_correlation(G(.3), op.Normal(), beta=0), "beta"),
    (lambda: op.plan_correlation(G(.3), op.Normal(), beta=.2, reliability=(.9, 1),
                                 effect_scale="underlying"), "reliability"),
    (lambda: op.plan_correlation(G(.3), op.Normal(), beta=.3).estimate_power(50, cutoffs=[.1]),
     "cutoffs"),
    (lambda: op.plan_comparison(G(.3), odds_ratio=1.5), "Genotype"),
    (lambda: op.plan_correlation(G(.3, 1_000_000), op.Normal(features=1000), beta=.3), "alpha="),
])
def test_messages(call, message):
    with pytest.raises(ValueError, match=message):
        call()
