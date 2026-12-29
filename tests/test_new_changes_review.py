"""Mistakes found in the review of genotypes, control arms, single cells and assay effects."""

import numpy as np
import pytest
from scipy.stats import multinomial, nct, t

import omnipower as op

G = op.Genotype


def reference(n, f, beta, alpha=.05):
    """Power of the slope test, averaged over every possible set of genotypes."""
    h, j = np.tril_indices(n + 1)
    counts = np.c_[n - h, h - j, j]
    sxx = counts[:, 1] + 4 * j - (counts[:, 1] + 2 * j)**2 / n
    use = sxx > 0
    p = multinomial.pmf(counts[use], n, [(1 - f)**2, 2 * f * (1 - f), f * f])
    size = beta * np.sqrt(sxx[use] / (1 - 2 * f * (1 - f) * beta**2))
    cv = t.isf(alpha / 2, n - 2)
    return p @ (nct.sf(cv, n - 2, size) + np.nan_to_num(nct.cdf(-cv, n - 2, size)))


@pytest.mark.parametrize("n, maf, beta, alpha", [
    (39, .01, 3, .05), (89, .01, 3, .05), (20, .3, 1, .05), (60, .05, 1, .001), (150, .5, .5, 5e-8),
    (200, .02, 1, .01), (240, .4, .3, .05)])
def test_formula_averages_over_the_genotypes_drawn(n, maf, beta, alpha):
    s = op.plan_correlation(G(maf), op.Normal(), beta=beta, alpha=alpha)
    assert s.estimate_power(n, method="formula").power == pytest.approx(
        reference(n, maf, beta, alpha), abs=.002)


def test_formula_knows_that_nobody_may_carry_the_allele():
    s = op.plan_correlation(G(.01), op.Normal(), beta=3)
    assert s.estimate_sample_size(method="formula").n == 89
    for rho in (1, -1):
        s = op.plan_correlation(G(.01), op.Normal(), rho=rho)
        assert s.estimate_power(39, method="formula").power == pytest.approx(1 - .99**78, abs=1e-6)
        assert s.estimate_power(39, simulations=400).power == pytest.approx(1 - .99**78, abs=.08)


@pytest.mark.parametrize("maf", [[.5, .1], [.1, .5]])
def test_observed_beta_must_be_possible_for_every_variant(maf):
    options = dict(effect_scale="observed", reliability=(1, .4))
    with pytest.raises(ValueError, match="observed beta of 1.1"):
        op.plan_correlation(G(maf), op.Normal(), beta=1.1, **options)
    op.plan_correlation(G(maf), op.Normal(), beta=.85, **options)


def test_impossible_partners_do_not_lose_the_answer():
    s = op.plan_correlation(G(.3, 10), op.Normal(), beta=.7)
    assert 40 < s.estimate_sample_size(simulations=100).n < 100


def test_missing_low_values_need_a_scale():
    x = op.Proteomics(.5, missing=.5)
    for options, message in (({}, "specify the effect scale"), ({"effect_scale": "observed"}, "not supported")):
        with pytest.raises(ValueError, match=message):
            op.plan_correlation(x, op.Normal(), rho=.6, **options)
        with pytest.raises(ValueError, match=message):
            op.plan_correlation(G(.3), x, beta=.6, **options)
    op.plan_correlation(x, op.Normal(), rho=.6, effect_scale="underlying")


@pytest.mark.parametrize("trait", [op.RNASeq(1e6, 1.), op.SingleCell(1e4, .5, 100),
                                   op.Microbiome(1e6, 1.5)])
def test_beta_on_counts_is_the_slope_of_the_log(trait):
    seen = {}

    def test(x, y, pairs):
        seen["x"], seen["y"] = x["X1"], np.log(y["Y1"] + .5)
        return {pairs[0]: 1}
    op.plan_correlation(G(.05), trait, beta=1., effect_scale="underlying", test=test).estimate_power(
        100_000, simulations=1)
    x, y = seen["x"], seen["y"]
    slope = np.cov(x, y)[0, 1] / x.var(ddof=1)
    assert slope / y.std() == pytest.approx(1, abs=.03)


def test_rare_variant_and_strong_link_with_counts():
    for maf in (.001, 1e-5):
        op.plan_correlation(G(maf), op.RNASeq(10, .3), rho=.7, effect_scale="underlying"
                            ).estimate_power(3000, simulations=3)


def test_units_do_not_matter_for_the_slope_test():
    a, b = (op.plan_correlation(G(.25), op.Normal(sd=sd), beta=.5).estimate_power(
        100, simulations=100).power for sd in (1, 1e-12))
    assert a == b > .5


def test_donors_cannot_differ_less_than_not_at_all():
    with pytest.raises(ValueError, match="dispersion"):
        op.SingleCell(.5, -.01, cells=10)


def test_control_label_of_cells_keeps_its_type():
    y = np.random.default_rng(2).poisson(3, (200, 10))
    who = np.repeat(np.arange(10), 20)
    a = op.SingleCell.from_pilot(y, donor=who, groups=np.repeat([0., 1.], 100), control=0)
    b = op.SingleCell.from_pilot(y, donor=who, groups=np.repeat(["a", "b"], 100), control="a")
    np.testing.assert_array_equal(a.mean, b.mean)


def test_formula_search_keeps_notes():
    r = op.plan_comparison(op.SingleCell(.5, .1, 100), fold_change=1.5).estimate_sample_size(
        method="formula")
    assert any("donors" in note for note in r.notes)


def test_beta_is_not_called_a_correlation():
    for scale in ("observed", "underlying"):
        text = str(op.plan_correlation(G(.3), op.Normal(), beta=.35, effect_scale=scale
                                       ).estimate_power(50, method="formula"))
        assert "per copy" in text and "correlation" not in text
