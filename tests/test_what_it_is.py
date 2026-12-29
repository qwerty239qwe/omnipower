"""Printing the data says what it stands for, and plans warn if every feature was given the same numbers."""

import numpy as np
import pytest

import omnipower as op


@pytest.mark.parametrize("data, text", [
    (op.RNASeq(mean=50, dispersion=.3), "RNASeq: 1 feature\n  mean: 50\n  dispersion: 0.3"),
    (op.RNASeq(mean=50, dispersion=.3, features=1000),
     "RNASeq: 1,000 features, identical parameters\n  mean: 50\n  dispersion: 0.3"),
    (op.Proteomics(cv=[.9, .5], features=["IL6", "TNF"]),
     "Proteomics: 2 features (IL6, TNF), individual parameters\n  cv: 0.5 to 0.9, median 0.7"),
    (op.Metabolomics(cv=.6, missing=.2), "Metabolomics: 1 feature\n  cv: 0.6\n  missing: 0.2"),
    (op.SingleCell(mean=.5, dispersion=.1, cells=100),
     "SingleCell: 1 feature\n  mean: 0.5 per cell\n  dispersion: 0.1\n  cells: 100\n  cell_dispersion: 0.5"),
    (op.Microbiome(mean=1234, log_sd=1.5), "Microbiome: 1 feature\n  mean: 1,234\n  log_sd: 1.5"),
    (op.Genotype(maf=.3), "Genotype: 1 feature\n  maf: 0.3"),
    (op.PolygenicScore(r2=.05), "PolygenicScore: explains 5.0% of the trait"),
    (op.PolygenicScore(r2=.05, prevalence=.01), "PolygenicScore: explains 5.0% of the liability"),
    (op.PolygenicScore(odds_ratio=1.5), "PolygenicScore: cases score 0.41 SDs higher than controls"),
    (op.PolygenicScore(heritability=.5), "PolygenicScore: trait with heritability 0.5; add gwas_n to plan a study, or folds in plan_score"),
])
def test_prints_what_it_stands_for(data, text):
    assert repr(data) == text


def test_prints_what_a_pilot_taught():
    counts = np.random.default_rng(0).negative_binomial(5, .05, (20, 30))
    genes = op.RNASeq.from_pilot(counts)
    first, mean, *_ = repr(genes).splitlines()
    assert first == "RNASeq: 30 features from a pilot, individual parameters"
    assert f"median {np.median(genes.mean):.0f}" in mean
    donors = op.SingleCell.from_pilot(np.random.default_rng(0).poisson(2, (200, 12)), np.repeat(np.arange(10), 20))
    assert "median 2 per cell" in repr(donors) and "cells: 20" in repr(donors)


def alike(data, **options):
    study = op.plan_comparison(data, **options)
    return any("identical variation" in note for note in study.estimate_power(20, simulations=5).notes)


def test_warns_if_all_features_are_alike():
    """In six real data sets such plans were too small, see validation/one_value.py."""
    assert alike(op.RNASeq(50, .3, 100), fold_change=2)
    assert alike(op.Proteomics(.5, 100), fold_change=2, paired=True, within_person=.5)
    assert not alike(op.RNASeq(50, .3), fold_change=2)                                  # one gene
    assert not alike(op.Proteomics(np.linspace(.3, .9, 100)), fold_change=2)
    assert not alike(op.Proteomics(.5, ["IL6", "TNF"]), fold_changes={"IL6": 2})        # only its own matters
    assert not alike(op.Normal(features=100), cohens_d=1)                               # in SDs already
