# omnipower

Sample size and power estimation for omics studies, by simulation or formula.

[![PyPI](https://img.shields.io/pypi/v/omnipower)](https://pypi.org/project/omnipower/)
[![Python](https://img.shields.io/pypi/pyversions/omnipower)](https://pypi.org/project/omnipower/)
[![CI](https://github.com/qwerty239qwe/omnipower/actions/workflows/ci.yml/badge.svg)](https://github.com/qwerty239qwe/omnipower/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/omnipower/badge/?version=latest)](https://omnipower.readthedocs.io/en/latest/)
[![License](https://img.shields.io/pypi/l/omnipower)](https://github.com/qwerty239qwe/omnipower/blob/main/LICENSE)

![Power against participants per group for three effects in 856 proteins. For 80% power, a 2-fold change requires 12 participants per group, 1.5-fold 33 and 1.3-fold 77.](https://omnipower.readthedocs.io/en/latest/img/protein-power.svg)

- **One interface** for bulk and single-cell RNA-seq, proteomics, metabolomics, microbiome and genotype data
- **No pilot data required:** 31 public datasets are included
- **Validated on real data:** for known effects, predicted power was off by 3.1 percentage points on average ([98 comparisons](https://omnipower.readthedocs.io/en/latest/accuracy/))
- **Lightweight:** requires only NumPy and SciPy

## Installation

Requires Python 3.11 or later. pandas and matplotlib are optional, for reading tables and plotting. In a [uv](https://docs.astral.sh/uv/) project:

```bash
uv add omnipower pandas matplotlib
```

Or with pip:

```bash
python -m pip install omnipower pandas matplotlib
```

## Quickstart

### Sample size for a case-control study

Detect a 1.5-fold change in 10% of proteins, with variability taken from a public cerebrospinal fluid dataset:

```python
import omnipower as op

proteins = op.Proteomics.from_reference("Bader2020")
study = op.plan_comparison(proteins, fold_change=1.5, changed_fraction=0.1)
result = study.estimate_sample_size(power=0.8)
print(result.summarize())
```

```text
The study requires 33 cases and 33 controls with usable data. Such a study is
expected to detect 80% (average power) of the proteins that differ 1.5-fold,
using limma's moderated t-test at a false discovery rate of 5%
(Benjamini-Hochberg, 856 proteins tested). ...
```

`op.list_references()` lists all included datasets.

### Power from pilot data

RNA-seq raw counts (samples in rows, genes in columns), 20 samples per group:

```python
import pandas as pd

genes = op.RNASeq.from_pilot(pd.read_csv("counts.csv", index_col=0))
study = op.plan_comparison(genes, fold_change=2, changed_fraction=0.05)
print(study.estimate_power(n=20))
```

### Power curves

The chart at the top compares three effect sizes for the proteins of the first example:

```python
for fold in (1.3, 1.5, 2):
    study = op.plan_comparison(proteins, fold_change=fold, changed_fraction=0.1)
    curve = study.estimate_power_curve(n=range(10, 101, 10), simulations=100)
    ax = curve.plot(label=f"{fold}-fold")
ax.set_title("Case-control study of 856 cerebrospinal fluid proteins")
ax.figure.savefig("power.png")
```

### Other designs

```python
# Paired: one metabolite before and after an intervention
paired = op.plan_comparison(op.Metabolomics(cv=0.6), fold_change=1.5, paired=True, within_person=0.5)
print("Paired:", paired.estimate_sample_size(method="formula").n, "participants")

# Cross-omics correlation: 100 proteins and 50 metabolites
proteins = op.Proteomics(cv=0.5, features=100)
metabolites = op.Metabolomics(cv=0.6, features=50)
correlation = op.plan_correlation(proteins, metabolites, rho=0.5)
print(f"Correlation: {correlation.estimate_power(n=100).power:.0%} power with 100 participants")

# Polygenic score: association with a disease
score = op.plan_score(op.PolygenicScore(odds_ratio=1.5))
print("Polygenic score:", score.estimate_sample_size(method="formula").n, "per group")
```

```text
Paired: 17 participants
Correlation: 85% power with 100 participants
Polygenic score: 97 per group
```

## Documentation

See the [user guide](https://omnipower.readthedocs.io/en/latest/), in particular:

- [Getting started](https://omnipower.readthedocs.io/en/latest/first-plan/)
- [Input data](https://omnipower.readthedocs.io/en/latest/data/)
- [Effect sizes](https://omnipower.readthedocs.io/en/latest/effects/)
- [Validation](https://omnipower.readthedocs.io/en/latest/accuracy/)
- [Limitations](https://omnipower.readthedocs.io/en/latest/limits/)

Version 0.1.0 is an early release. Review the limitations before using it for a grant or ethics application.

## License

[MIT](https://github.com/qwerty239qwe/omnipower/blob/main/LICENSE). The included public datasets keep their own terms, given in the `license` field of `op.list_references()`.
