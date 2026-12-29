# Input data

Power depends on the properties of the data. In omnipower these are described by one object, called a **layer**, such as
`op.RNASeq(...)`.

## Data layers

A layer represents a complete data table, with one row per participant and one column per feature:

| | *IL6* | *TNF* | *ACTB* |
|---|---:|---:|---:|
| Participant 1 | 12 | 55 | 910 |
| Participant 2 | 31 | 48 | 1,020 |
| Participant 3 | 8 | 71 | 870 |

Its parameters describe **one feature at a time**: the average level of a gene, and its **variation between participants**.
Values of different genes are never combined.

| Code | Represents |
|---|---|
| `op.RNASeq(mean=50, dispersion=0.3)` | One gene |
| `op.RNASeq(mean=50, dispersion=0.3, features=1000)` | 1,000 genes with identical parameters: 50 reads on average and the same dispersion |
| `op.RNASeq(mean=[17, 58, 933], dispersion=[0.5, 0.1, 0.02])` | Three genes with individual parameters |
| `op.RNASeq.from_pilot(table)` | All genes of an existing table, with parameters estimated for each |
| `op.RNASeq.from_reference("SRP071965")` | All genes of a public reference dataset |

The number of participants is not part of a layer. Printing a layer shows its contents:

```python
import omnipower as op

print(op.RNASeq(mean=50, dispersion=0.3, features=1000))
```

```text
RNASeq: 1,000 features, identical parameters
  mean: 50
  dispersion: 0.3
```

!!! warning "Identical parameters underestimate the sample size"
    Genes differ in variability, and variable genes require larger samples. In six real datasets, plans that assigned the same
    typical value to every feature were always too small:

    | Data | n per group, one typical value | n per group, full table |
    |---|---:|---:|
    | Genes, psoriasis | 9 | 14 |
    | Genes, childhood Crohn's | 12 | 24 |
    | Metabolites, two cohorts | 53 and 81 | 68 and 92 |
    | Microbes, two cohorts | 17 and 27 | 22 and 33 |

    omnipower adds a note to such plans.

## Sources of input values

### Existing data (recommended)

Supply a table from a similar population, measured with the same method. The parameters of every feature are estimated from it:

```python
import numpy as np
import pandas as pd

# Simulated example data: 20 participants, 200 metabolites
# With real data: table = pd.read_csv("levels.csv", index_col=0)
rng = np.random.default_rng(1)
spread = rng.uniform(0.2, 1, 200)
table = pd.DataFrame(rng.lognormal(sigma=spread, size=(20, 200)))

metabolites = op.Metabolomics.from_pilot(table)
print(metabolites)
```

```text
Metabolomics: 200 features from a pilot, individual parameters
  cv: 0.18 to 1.6, median 0.61
```

Suitable tables are:

- **Pilot data** of your own, even from a small pilot. See [Pilot data](pilots.md).
- **Public datasets** from the same tissue and method: GEO or recount3 for RNA-seq, CELLxGENE for single cells, MetaboLights or
  Metabolomics Workbench for metabolites, PRIDE for proteins, curatedMetagenomicData for microbes. They are less reliable than
  your own pilot data, because labs and populations differ: plans were typically
  [off by a factor of 1.6](pilots.md#public-data-as-a-pilot), compared with 1.15 for ten participants
  of your own.

### Published summary statistics

This source suits studies of one or a few features. Publications rarely report a `cv`, but it can be calculated:

| Reported | `cv` |
|---|---|
| Mean and SD | SD / mean |
| Mean and standard error (SEM) | SEM x √n / mean |
| Median and quartiles | √(exp(s²) - 1), with s = ln(upper / lower quartile) / 1.35 |
| SD of log2 values | √(exp(s²) - 1), with s = 0.69 x SD |

Use the values of the control group. For example, for IL-6 with a median of 2.0 and quartiles of 1.3 and 3.1 pg/ml:

```python
s = np.log(3.1 / 1.3) / 1.35
cv = np.sqrt(np.exp(s**2) - 1)
print(f"{cv:.2f}")
```

```text
0.72
```

For counts, edgeR and DESeq2 estimate the `dispersion` of every gene. Both need a count table, so `from_pilot` is simpler.

### Public reference datasets

omnipower includes parameters from public studies of blood, skin, liver, gut and spinal fluid. To list the suitable ones:

```python
print(op.list_references(op.RNASeq, tissue="blood"))
```

```text
RNASeq  SRP071965  blood  74 participants   healthy teenagers                       21,109 features  27.3M reads
RNASeq  SRP126583  blood  31 participants   healthy people exposed to tuberculosis  19,554 features  22.8M reads
RNASeq  SRP136102  blood  60 participants   lupus patients and healthy people       23,669 features  20M reads
RNASeq  SRP062966  blood  117 participants  lupus patients and healthy people       20,924 features  96.2M reads
```

These studies all sampled blood, but from different populations and in different labs. Compare the plans from each:

```python
for study in op.list_references(op.RNASeq, tissue="blood"):
    genes = op.RNASeq.from_reference(study.name, reads=30e6)
    plan = op.plan_comparison(genes, fold_change=1.5)
    print(study.name, plan.estimate_sample_size(simulations=10).n)
```

```text
SRP071965 25
SRP126583 43
SRP136102 33
SRP062966 51
```

With 20,000 genes, 10 simulations are sufficient and much faster than the default of 1,000.

The [power curves](results.md#power-curves) show the same differences:

![Power against participants per group for the four studies. They reach 80% power at 25 to 51 participants per group.](img/four-labs.svg)

The estimates vary widely, so compare them before choosing one. Use the study closest to yours in population and
methods, or the largest estimate to be conservative. Pilot data from ten of your own participants are preferable.

| Data | Studies | Difference between plans from two labs, same tissue |
|---|---|---:|
| `RNASeq` | Blood, skin, liver, rectum | 1.6-fold on average, up to 2.1 |
| `SingleCell` | Five cell types of blood | 1.8-fold, up to 3.1 |
| `Microbiome` | Stool | 1.4-fold, up to 1.7 |
| `Metabolomics` | Stool, blood plasma | 1.5-fold, up to 1.8 |
| `Proteomics` | Blood plasma, spinal fluid | Only one pair to compare |

**Contents of a reference dataset**

- The parameters of its layer for every feature, such as `mean` and `dispersion`. They are available as `genes.mean`,
  `genes.dispersion` and `genes.ids`.
- The parameters were estimated from the raw data with `from_pilot`. Averages are those of healthy participants, if the study
  has any. Patients and healthy participants were kept apart, so differences between them don't count as variation.
- Correlations between features are not included, unlike with your own table, so no range for `n` is reported. The effect on
  plans is small: they differed by 4% on average from plans based on the full table, and 28 of 31 were within 10%.
- Effect sizes are not included. [They must be chosen](effects.md).
- `study.source` links to the raw data, and `study.license` states the terms of use. Cite the study if you use it.

`Genotype` has no reference datasets: take `maf` from a database such as gnomAD.

### Sensitivity analysis

If no source is available, compare several values:

```python
for cv in (0.4, 0.7, 1.0):
    study = op.plan_comparison(op.Proteomics(cv=cv), fold_change=1.5)
    print(cv, study.estimate_sample_size(method="formula").n)
```

```text
0.4 16
0.7 40
1.0 68
```

If the estimates differ too much for a decision, a small pilot study is worthwhile.

## Available layers

The layer defines the distribution of the values. Its parameters define their level and variability.

| Data | Layer | Parameters |
|---|---|---|
| Bulk RNA-seq read counts | `RNASeq` | `mean`, `dispersion` |
| Single-cell RNA-seq, one cell type | `SingleCell` | `mean` per cell, `dispersion`, `cells` |
| Microbiome read counts | `Microbiome` | `mean`, `log_sd` |
| Metabolites | `Metabolomics` | `cv` |
| Proteins, cytokines | `Proteomics` | `cv` |
| Log-transformed values, scores | `Normal` | `mean`, `sd` |
| Binary data, such as mutation status | `Binary` | `p` |
| Genetic variants: 0, 1 or 2 copies | `Genotype` | `maf` |

Two general layers cover similar data: `Counts` for other counts, and `LogNormal` for other positive, skewed values. `Binary` is
available only for [group comparisons](groups.md), and `Genotype` only for [association studies](variants.md). All others
support both.

## Parameters

All parameters describe one feature (a gene, protein, metabolite or microbe) across participants of the same group.

| Parameter | Definition |
|---|---|
| `mean` | Average count of the feature at the planned sequencing depth |
| `dispersion` | Variation between participants beyond counting noise |
| `cv` | Coefficient of variation between participants: standard deviation / mean, before log transformation. 0.6 is 60% |
| `log_sd` | Variation between participants for microbes: SD of the natural log. Typical values were 1.4 and 1.9 in two gut cohorts |
| `sd` | Standard deviation between participants, for `Normal` |
| `p` | Proportion of controls with the characteristic |
| `maf` | Minor allele frequency, from public databases |

omnipower does not guess these values, because they differ too much between tissues and cohorts.

!!! warning "Technical variation is not biological variation"
    Repeated runs of a pooled QC sample measure the precision of the instrument, not the variation between participants. Their
    `cv` is far too small: for a 1.5-fold change, 0.1 gives a plan of 3 per group, and 0.6 gives 31.

## Feature names

`features` accepts a number or a list of names:

```python
panel = op.Proteomics(cv=0.6, features=["IL6", "TNF", "CRP"])
```

Here all three proteins have the same `cv`. To specify individual values:

```python
panel = op.Proteomics(cv=[0.9, 0.7, 0.5], features=["IL6", "TNF", "CRP"])
study = op.plan_comparison(panel, fold_changes={"IL6": 1.5})
```

With so few features, specify which ones change, as shown. The default of 5% would round to none.

!!! warning "Common errors"
    - **Log-transformed values:** use `Normal`, not `Metabolomics` or `Proteomics`.
    - **Microbiome data:** use `Microbiome`, not `Counts`. A published dispersion gives plans that are too small.
    - **Values below the detection limit:** see [Missing values and microbiome data](assays.md).
