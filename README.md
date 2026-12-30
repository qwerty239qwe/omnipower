# omnipower

Sample size and power estimation for omics studies, by simulation or formula.

Supports bulk and single-cell RNA-seq, proteomics, metabolomics, microbiome and genotype data.

## Installation

Requires Python 3.11 or later. In a [uv](https://docs.astral.sh/uv/) project:

```bash
uv add omnipower pandas matplotlib
```

Or with pip:

```bash
python -m pip install omnipower pandas matplotlib
```

pandas and matplotlib are optional, for reading tables and plotting.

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

Power by sample size for three effect sizes:

```python
proteins = op.Proteomics(cv=0.5, features=100)      # 100 proteins, coefficient of variation 50%
for fold in (1.3, 1.5, 2):
    study = op.plan_comparison(proteins, fold_change=fold, changed_fraction=0.1)
    curve = study.estimate_power_curve(n=range(10, 101, 10), simulations=200)
    ax = curve.plot(label=f"{fold}-fold")
ax.figure.savefig("power.png")
```

![Power against participants per group for three effects. For 80% power, a 2-fold change requires 16 participants per group, 1.5-fold 40 and 1.3-fold about 90.](https://omnipower.readthedocs.io/en/latest/img/power-curves.svg)

### Other designs

```python
# Paired: one metabolite before and after an intervention
paired = op.plan_comparison(op.Metabolomics(cv=0.6), fold_change=1.5, paired=True, within_person=0.5)
print("Paired:", paired.estimate_sample_size(method="formula").n, "participants")

# Cross-omics correlation: proteins and metabolites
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
