"""Public studies that users can start from: named, visible, and never blended."""

import numpy as np
import pytest

import omnipower as op

LAYERS = [op.RNASeq, op.SingleCell, op.Microbiome, op.Metabolomics, op.Proteomics]


def test_lists_studies_and_filters_them():
    every = op.list_references()
    assert {r.layer for r in every} == {layer.__name__ for layer in LAYERS}
    blood = op.list_references(op.RNASeq, tissue="Blood")
    assert blood and all(r.layer == "RNASeq" and "blood" in r.tissue for r in blood)
    assert blood == op.list_references("RNASeq", "blood")
    lines = repr(blood).splitlines()
    assert len(lines) == len(blood)
    assert all(r.name in line and r.who in line and f"{r.people} participants" in line for r, line in zip(blood, lines))


def test_nothing_found_says_what_there_is():
    with pytest.raises(ValueError, match="blood.*skin"):
        op.list_references(op.RNASeq, tissue="tooth")
    with pytest.raises(ValueError, match="RNASeq"):
        op.list_references(op.Binary)
    with pytest.raises(ValueError, match="SRP071965"):
        op.RNASeq.from_reference("blood")       # a tissue is not a study: choose one
    with pytest.raises(ValueError, match="no public studies.*Counts"):
        op.Counts.from_reference("SRP071965")


@pytest.mark.parametrize("ref", op.list_references(), ids=lambda r: f"{r.layer}-{r.name}")
def test_every_study_loads_and_matches_its_entry(ref):
    layer = getattr(op, ref.layer).from_reference(ref.name)
    assert layer.n_features == ref.features == len(set(layer.ids))
    assert ref.people >= 8 and ref.source.startswith("https://") and ref.license
    assert ref.name in repr(layer) and ref.who in repr(layer) and "individual parameters" in repr(layer)
    assert layer.describe()["reference"] == ref.name


@pytest.mark.parametrize("cls", LAYERS)
def test_at_least_two_labs_for_a_tissue(cls):
    """One study alone looks more certain than it is."""
    tissues = [r.tissue.split(",")[0] for r in op.list_references(cls)]
    assert max(map(tissues.count, tissues)) >= 2


def test_same_as_typing_the_numbers():
    genes = op.RNASeq.from_reference("SRP071965")
    typed = op.RNASeq(mean=genes.mean, dispersion=genes.dispersion, features=genes.ids)
    a, b = (op.plan_comparison(g, fold_changes={"CD4": 1.5}).estimate_power(20, simulations=20, seed=1)
            for g in (genes, typed))
    assert a.power == b.power
    assert any("SRP071965" in note for note in a.notes) and not any("SRP071965" in note for note in b.notes)


def test_reads_and_cells_are_those_of_your_study():
    ref, = (r for r in op.list_references(op.RNASeq) if r.name == "SRP071965")
    own, half = op.RNASeq.from_reference(ref.name), op.RNASeq.from_reference(ref.name, reads=ref.reads / 2)
    np.testing.assert_allclose(half.mean, own.mean / 2)
    np.testing.assert_array_equal(half.dispersion, own.dispersion)
    with pytest.raises(ValueError, match="reads"):
        op.RNASeq.from_reference(ref.name, reads=0)
    name = op.list_references(op.SingleCell)[0].name
    few, many = (op.SingleCell.from_reference(name, cells=c) for c in (20, 200))
    np.testing.assert_allclose(many.mean, 10 * few.mean)
    assert few.cells == 20 and (few.dispersion >= many.dispersion).all()


def test_links_carry_the_note_too():
    names = [r.name for r in op.list_references(op.Metabolomics, "stool")]
    layer = op.Metabolomics.from_reference(names[0])
    study = op.plan_correlation(layer, op.Normal(), rho=.5, effect_scale="underlying")
    assert any(names[0] in note for note in study.estimate_power(40, simulations=5).notes)
