import json
from textwrap import dedent

import numpy as np
import pytest

import omnipower as op

PROTEINS = op.Proteomics(cv=0.5, features=200)
PILOT = np.random.default_rng(1).lognormal(sigma=.5, size=(12, 20))
SETS = {"immune": [f"F{i}" for i in range(1, 7)], "growth": [f"F{i}" for i in range(7, 13)]}


def flat(result):
    """The text without its line breaks and column gaps."""
    return " ".join(result.summarize().split())


def groups(data=PROTEINS, n=30, method="simulation", **plan):
    study = op.plan_comparison(data, **({"fold_change": 1.5, "changed_fraction": 0.1} | plan))
    return study.estimate_power(n, method=method, simulations=20)


def links(x, y, n=60, method="simulation", cutoffs=None, **plan):
    return op.plan_correlation(x, y, **plan).estimate_power(n, method=method, simulations=20, cutoffs=cutoffs)


def test_the_whole_text():
    study = op.plan_comparison(PROTEINS, fold_change=1.5, changed_fraction=0.1, dropout=0.1,
                               correction="bonferroni")
    r = study.estimate_sample_size(method="formula")
    k = r.n_recruited["cases"]
    assert r.summarize() == dedent(f"""\
        The study requires {r.n} cases and {r.n} controls with usable data. Allowing for 10%
        dropout, we will recruit {k} of each ({2 * k} in total). Such a study is expected
        to detect {r.power:.0%} (average power) of the proteins that differ 1.5-fold, using a
        t-test at a family-wise error rate of 5% (Bonferroni, 200 proteins tested).
        The parameters of the proteins are assumed, not measured. Calculated by
        formula with omnipower {r.to_dict()["omnipower"]}.

        Assumption              Value     Source
        Proteins tested         200       chosen
        Variation (cv)          0.5       chosen, the same for every protein
        Proteins that differ    20 (10%)  chosen
        Size of the difference  1.5-fold  chosen
        Family-wise error rate  5%        chosen
        Dropout                 10%       chosen

        Note: all features have identical variation, which underestimates the sample
        size: in six real datasets, 1.1 to 2 times as many participants were needed.
        See from_pilot.""")


@pytest.mark.parametrize("plan, says", [
    ({}, "A study of 30 cases and 30 controls with usable data is expected to detect"),
    ({"dropout": 0.1}, "Allowing for 10% dropout, we will recruit 34 of each (68 in total)."),
    ({"ratio": 2, "dropout": 0.1}, "we will recruit 34 cases and 67 controls (101 in total)."),
    ({"n_controls": 100, "dropout": 0.1}, "we will recruit 34 cases, besides the 100 controls."),
    ({"fold_change": 0.5}, "of the proteins that differ 0.5-fold (a decrease), using"),
    ({"paired": True, "within_person": 0.5, "dropout": 0.1}, "we will recruit 34 pairs."),
    ({"paired": True, "within_person": 0.5}, "A study of 30 pairs with usable data is expected to detect"),
    ({"paired": True, "within_person": 0.5}, "of the proteins that change 1.5-fold, using a paired t-test"),
    ({"paired": True, "within_person": 0.5}, "Correlation within a person 0.5 chosen"),
    ({"correction": "holm"}, "at a family-wise error rate of 5% (Holm, 200 proteins tested)"),
    ({"correction": None}, "at a significance level of 5%, not corrected for testing 200 proteins"),
    ({"changed_fraction": 0.005}, "the probability (power) of detecting the one protein that differs 1.5-fold is")])
def test_groups(plan, says):
    assert says in flat(groups(**plan))


def test_two_arms():
    text = flat(groups(paired=True, within_person=0.5, control_arm=True))
    assert "30 treated participants and 30 controls with usable data from both visits is" in text
    assert "that change 1.5-fold compared with the controls, using a t-test on changes" in text


def test_one_feature():
    text = flat(groups(op.Proteomics(cv=0.5), alpha=0.01))
    assert "In a study of 30 cases and 30 controls with usable data, the probability (power) of detecting a 1.5-fold difference is" in text
    assert "using a t-test at a significance level of 1%." in text
    assert "tested" not in text and "that differ" not in text and "Variation (cv) 0.5 chosen" in text


@pytest.mark.parametrize("data, effect, claim, row", [
    (op.Normal(), {"cohens_d": 0.8}, "detecting a difference of 0.8 SDs is", "difference 0.8 SDs chosen"),
    (op.Normal(), {"cohens_d": -0.8}, "detecting a difference of 0.8 SDs (a decrease) is", "0.8 SDs (a decrease)"),
    (op.Binary(p=0.2), {"odds_ratio": 5}, "detecting an odds ratio of 5 is", "difference odds ratio 5 chosen"),
    (op.Normal(features=20), {"cohens_d": 0.8}, "of the features that differ by 0.8 SDs,", "Features that differ 2 (10%)"),
    (op.Binary(p=0.2, features=20), {"odds_ratio": 5}, "of the features that differ by an odds ratio of 5,",
     "Proportion with the characteristic (p) 0.2 chosen, the same for every feature")])
def test_other_effects(data, effect, claim, row):
    text = flat(groups(data, fold_change=None, **effect))
    assert claim in text and row in text


def test_numbers_that_do_not_matter_are_left_out():
    assert "(sd)" not in flat(groups(op.Normal(), fold_change=None, cohens_d=0.8))


def test_named_effects():
    data = op.Proteomics(cv=0.5, features=["IL6", "TNF", "CRP", "ALB"])
    study = op.plan_comparison(data, fold_changes={"IL6": 1.5, "CRP": 3})
    text = flat(study.estimate_power(20, simulations=20))
    assert "of the proteins that differ, using" in text
    assert "Proteins that differ 2 (IL6, CRP) chosen" in text
    assert "Size of the difference 1.5 to 3-fold chosen" in text


def test_tells_defaults_from_choices():
    assert "Proteins that differ 10 (5%) default" in flat(groups(changed_fraction=None))
    assert "Proteins that differ 10 (5%) chosen" in flat(groups(changed_fraction=0.05))
    assert "False discovery rate 5% default" in flat(groups())
    assert "False discovery rate 10% chosen" in flat(groups(alpha=0.1))
    assert "Family-wise error rate 5% chosen" in flat(groups(correction="holm"))
    left, given = (op.SingleCell(mean=0.5, dispersion=0.1, cells=100, features=20, **more)
                   for more in ({}, {"cell_dispersion": 0.4}))
    assert "Variation between cells (cell_dispersion) 0.5 default" in flat(groups(left))
    assert "Variation between cells (cell_dispersion) 0.4 chosen" in flat(groups(given))


def test_a_public_study():
    ref = op.list_references(op.Proteomics)[0]
    r = groups(op.Proteomics.from_reference(ref.name))
    text = flat(r)
    assert (f"The parameters of the proteins are taken from {ref.name}, a public study of {ref.tissue} from {ref.people} "
            f"participants ({ref.who}).") in text
    assert f"Proteins tested {ref.features:,} {ref.name}" in text
    assert f"median {np.median(r.design.data.cv):.2g} ({r.design.data.cv.min():.2g} to " in text
    assert "assumed, not measured" not in text
    assert ref.source in text       # to cite it


def test_reads_and_cells_say_who_chose_them():
    ref = op.list_references(op.RNASeq)[0]
    own, theirs = (op.RNASeq.from_reference(ref.name, reads=reads) for reads in (30e6, None))
    assert own.describe()["reads"] == 30e6
    assert "Reads per participant 30,000,000 chosen" in flat(groups(own, 5))
    assert f"Reads per participant {ref.reads:,.0f} {ref.name}" in flat(groups(theirs, 5))
    cells = op.list_references(op.SingleCell)[0]
    own, theirs = (op.SingleCell.from_reference(cells.name, cells=k) for k in (100, None))
    assert "Cells per donor 100 chosen" in flat(groups(own, 5))
    assert f"Cells per donor {cells.cells:.0f} {cells.name}" in flat(groups(theirs, 5))


def test_a_pilot():
    study = op.plan_comparison(op.Proteomics.from_pilot(PILOT), fold_change=2.5)
    r = study.estimate_sample_size(simulations=100)
    text = flat(r)
    assert "The parameters of the proteins are estimated from a pilot of 12 participants." in text
    assert "Proteins tested 20 pilot" in text
    low, high = r.n_range
    assert f"Given the size of the pilot, the number needed could be {low} to {high} per group." in text
    assert f"Estimated from 100 simulated studies with omnipower {r.to_dict()['omnipower']} (seed 0)." in text
    r = study.estimate_power(8, simulations=20)
    assert "Given the size of the pilot, the power could be {:.0%} to {:.0%}.".format(*r.power_range) in flat(r)


def test_a_pilot_of_pairs():
    visit, person = np.repeat(["before", "after"], 6), np.tile(np.arange(6), 2)
    data = op.Proteomics.from_pilot(PILOT, groups=visit, person=person, control="before")
    text = flat(groups(data, 8, paired=True))
    assert "are estimated from a pilot of 6 pairs." in text and "Correlation within a person median" in text


def test_pilots_of_yes_or_no_and_of_genotypes():
    rng = np.random.default_rng(0)
    text = flat(groups(op.Binary.from_pilot(rng.binomial(1, 0.3, (40, 5))), fold_change=None, odds_ratio=5,
                       changed_fraction=0.2))
    assert "The parameters of the features are estimated from a pilot." in text and "Features tested 5 pilot" in text
    text = flat(links(op.Genotype.from_pilot(rng.binomial(2, 0.3, (50, 4))), op.Normal(), beta=0.8))
    assert "The parameters of the variants are estimated from a pilot." in text and "Variants measured 4 pilot" in text


def test_typed_numbers_ask_for_their_source():
    r = groups(op.Proteomics(cv=[0.3, 0.5, 0.9] * 5))
    text = flat(r)
    assert "Variation (cv) median 0.5 (0.3 to 0.9) given, one per protein" in text
    assert "Note: state the source of the parameters of the proteins." in text
    assert "assumed, not measured" not in text


def test_gene_sets():
    data = op.RNASeq.from_pilot(np.random.default_rng(0).poisson(100 * PILOT))
    text = flat(groups(data, 8, gene_sets=SETS, changed_fraction=None, changed_sets=["immune"]))
    assert "detecting the one gene set in which 50% of the genes differ 1.5-fold is" in text
    assert "on gene set scores at a false discovery rate of 5% (Benjamini-Hochberg, 2 gene sets tested)" in text
    assert "Genes measured 20 pilot" in text and "Gene sets tested 2 chosen" in text
    assert "Gene sets that differ 1 (immune) chosen" in text
    assert "Genes that differ in each 50% default" in text


def test_the_smallest_effect_is_worked_out_not_chosen():
    r = op.plan_comparison(PROTEINS, changed_fraction=0.1).estimate_detectable_effect(30, simulations=20)
    text = flat(r)
    assert r.solved_for == "effect"
    assert f"of the proteins that differ {r.effect:.3g}-fold, using" in text
    assert "This is the smallest difference that reaches this power." in text
    assert f"Size of the difference {r.effect:.3g}-fold calculated" in text


def test_links():
    x, y = op.Proteomics(cv=0.6, features=50), op.Metabolomics(cv=0.4, features=40)
    text = flat(links(x, y, rho=0.5, partner_fraction=0.1, dropout=0.1))
    assert "A study of 60 participants with both measurements is expected to detect" in text
    assert "we will recruit 67 participants." in text
    assert "of the links of rho = 0.5 between proteins and metabolites, using Spearman's correlation at" in text
    assert "(Benjamini-Hochberg, 2,000 pairs tested)" in text
    for row in ("Proteins measured 50 chosen", "Metabolites measured 40 chosen", "Links 4 chosen",
                "Links per linked metabolite 1 default", "Strength of a link rho = 0.5 chosen",
                "Proteins: variation (cv) 0.6 chosen", "Metabolites: variation (cv) 0.4 chosen"):
        assert row in text


def test_two_layers_that_are_alike():
    x, y = op.Microbiome(mean=100, log_sd=1.2, features=9, absent=0.2), op.Microbiome(mean=90, log_sd=1, features=7)
    text = flat(links(x, y, rho=0.8, partner_fraction=0.3, effect_scale="underlying"))
    assert "X: proportion of non-carriers (absent) 0.2" in text and "Y: average (mean) 90" in text
    assert "Microbes measured (x) 9 chosen" in text
    assert "between the two sets of microbes" in text
    assert text.count("are assumed, not measured") == 1


def test_shares_are_round():
    assert "Proteins that differ 2 (29%)" in flat(groups(op.Proteomics(cv=0.5, features=7), changed_fraction=0.3))


def test_names_stay_in_one_piece():
    for n in range(10, 20):
        text = groups(n=n, dropout=n / 100).summarize()
        assert "Benjamini-Hochberg" in text


def test_one_feature_with_several_partners():
    x, y = op.Proteomics(cv=0.6), op.Metabolomics(cv=0.6, features=50)
    text = flat(links(x, y, rho=0.5, partners=10))
    assert "Links 10 chosen" in text and "Links per" not in text
    assert "Proteins measured" not in text and "Protein: variation (cv) 0.6 chosen" in text
    assert "Links 1 default" in flat(links(x, y, rho=0.5))


def test_one_link():
    r = op.plan_correlation(op.Normal(), op.Normal(), rho=0.4).estimate_sample_size(method="formula")
    text = flat(r)
    assert (f"The study requires {r.n} participants with both measurements. The probability (power) of detecting a correlation of rho = 0.4 is then "
            f"{r.power:.0%}, using Spearman's correlation at a significance level of 5%.") in text
    assert "measured" not in text.split("Assumption")[1] and "Links" not in text


def test_named_links_and_cutoffs():
    pairs = {("X1", "Y1"): 0.3, ("X2", "Y2"): 0.6, ("X3", "Y3"): -0.7}
    x, y = op.Normal(features=5), op.Normal(features=5)
    r = links(x, y, pairs=pairs)
    text = flat(r)
    assert "of the links between the two sets of features, using" in text
    assert "Links 3 (X1-Y1, X2-Y2, X3-Y3) chosen" in text
    assert "Strength of a link rho = -0.7 to 0.6 chosen" in text
    r = links(x, y, 30, pairs=pairs, cutoffs=[0.5, 0.9])
    text = flat(r)
    assert f"detect {r.at(0.5).power:.0%} (average power) of the links with |rho| of at least 0.5" in text
    assert "0.9" not in text        # none is that strong
    text = flat(links(x, y, pairs=pairs, cutoffs=[0.9]))
    assert "No planned link has |rho| of at least 0.9, so power is not defined." in text
    text = flat(links(x, y, pairs=pairs, cutoffs=[0.3, 0.5]))
    assert "with |rho| of at least 0.3 and" in text
    r = op.plan_correlation(x, y, pairs=pairs, tested_pairs=list(pairs)).estimate_power(50, simulations=20)
    assert "Pairs tested 3 of 25 chosen" in flat(r)


def test_noisy_links():
    text = flat(links(op.Normal(), op.Normal(), rho=0.4, reliability=(0.8, 1), effect_scale="underlying"))
    assert "a correlation of rho = 0.4 (before measurement noise) is" in text
    assert "X: reliability 0.8 chosen" in text and "Y: reliability" not in text
    text = flat(links(op.Normal(), op.Normal(), rho=0.4, reliability=(0.8, 1), effect_scale="observed"))
    assert "a correlation of rho = 0.4 (as measured) is" in text


def test_genotypes():
    text = flat(links(op.Genotype(maf=0.3, features=10), op.Proteomics(cv=0.6, features=5), beta=0.4,
                      partner_fraction=0.2))
    assert "links of beta = 0.4 SDs per copy between variants and proteins" in text or "the one link of beta" in text
    assert "using linear regression on the number of copies at" in text
    assert "Variants: allele frequency (maf) 0.3 chosen, the same for every variant" in text


def test_scores():
    r = op.plan_score(op.PolygenicScore(r2=0.05)).estimate_sample_size(method="formula")
    text = flat(r)
    assert f"The probability (power) of showing that the score predicts the trait is then {r.power:.0%}, using linear regression" in text
    assert "Trait explained by the score (r2) 5% chosen" in text and "Strength" not in text
    disease = op.PolygenicScore(heritability=0.24, prevalence=0.01, gwas_n=(20_000, 40_000))
    text = flat(op.plan_score(disease).estimate_power(100, method="formula"))
    assert "the probability (power) of showing that cases and controls differ in the score is" in text
    assert "Liability explained by the score (r2) 6.7% calculated" in text
    for row in ("Heritability 0.24 chosen", "Prevalence 0.01 chosen", "GWAS (cases, controls) 20,000, 40,000 chosen"):
        assert row in text
    score = op.PolygenicScore(odds_ratios={"rs1": 1.2, "rs2": 1.4}, maf={"rs1": 0.2, "rs2": 0.3})
    text = flat(op.plan_score(score).estimate_power(100, simulations=20))
    assert "Odds ratios per copy 2 variants chosen" in text


def test_a_study_without_differences():
    r = op.plan_comparison(PROTEINS, fold_changes={}).estimate_power(10, simulations=50)
    text = flat(r)
    assert "No differences are planned, so power is not defined. The probability of any false finding is" in text
    assert "nan" not in text and "Size of" not in text
    r = links(op.Normal(features=3), op.Normal(features=3), pairs={})
    assert "No links are planned" in flat(r)


def test_your_own_analysis():
    def welch(cases, controls):
        return {k: 0.01 for k in cases}

    def strict(p):
        return p * 2

    text = flat(groups(test=welch, correction=strict))
    assert "using a custom test (welch) at an error rate of 5% (custom correction (strict), 200 proteins tested)" in text
    assert "using a custom test at" in flat(groups(test=lambda a, b: {k: 0.5 for k in a}))


def test_extremes_are_not_rounded_to_certainty():
    assert "over 99% (average power) of" in flat(groups(n=500))
    assert "under 1% (average power) of" in flat(groups(n=5, fold_change=1.05))


def test_every_point_of_a_curve_has_one():
    curve = op.plan_comparison(PROTEINS, fold_change=1.5).estimate_power_curve([20, 40], simulations=20)
    assert "of 40 cases" in flat(curve.results[1])


def test_fits_a_page_and_any_console():
    r = groups(op.Proteomics.from_reference(op.list_references(op.Proteomics)[0].name))
    assert r.summarize().isascii()
    assert max(map(len, r.summarize().splitlines())) <= 100


def test_the_record_says_what_was_asked():
    study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
    n, power = study.estimate_sample_size(method="formula"), study.estimate_power(20, method="formula")
    assert [json.loads(json.dumps(r.to_dict()))["solved_for"] for r in (n, power)] == ["n", "power"]
