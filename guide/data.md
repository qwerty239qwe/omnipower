# Describe your data

To plan a study, omnipower makes up data like yours. So it needs to know what your data look like. You tell it with one
object, called a **layer**, such as `op.RNASeq(...)`.

## One object is a whole data set

Think of the table that you will collect: a row for every person, a column for every gene.

| | *IL6* | *TNF* | *ACTB* |
|---|---:|---:|---:|
| Person 1 | 12 | 55 | 910 |
| Person 2 | 31 | 48 | 1,020 |
| Person 3 | 8 | 71 | 870 |

The layer stands for that whole table. Its numbers describe **one column at a time**: how high a gene is in the average
person, and how much **people differ** in it. They never mix different genes.

| You write | It stands for |
|---|---|
| `op.RNASeq(mean=50, dispersion=0.3)` | One gene |
| `op.RNASeq(mean=50, dispersion=0.3, features=1000)` | 1,000 genes that are all alike: 50 reads on average, and people differ equally in each |
| `op.RNASeq(mean=[17, 58, 933], dispersion=[0.5, 0.1, 0.02])` | Three genes, each with its own numbers |
| `op.RNASeq.from_pilot(table)` | All genes of a real table, each with its own numbers, worked out for you |
| `op.RNASeq.from_reference("SRP071965")` | All genes of a public study that you chose from a list |

You don't say how many people there are. That is the question. Print a layer to see what it stands for:

```python
import omnipower as op

print(op.RNASeq(mean=50, dispersion=0.3, features=1000))
```

```text
RNASeq: 1,000 features, all alike
  mean: 50
  dispersion: 0.3
```

!!! warning "The same number for 1,000 genes is only a rough idea"
    Real genes differ a lot, and the variable ones need more people. In six real data sets, plans that gave every
    feature the same typical number were always too small:

    | Data | People per group, one typical number | From the whole table |
    |---|---:|---:|
    | Genes, psoriasis | 9 | 14 |
    | Genes, childhood Crohn's | 12 | 24 |
    | Metabolites, two cohorts | 53 and 81 | 68 and 92 |
    | Microbes, two cohorts | 17 and 27 | 22 and 33 |

    omnipower adds a note to such plans.

## Where do I get the numbers?

### From a table of similar data: best

You don't calculate anything. Give omnipower a table of people like yours, measured the same way, and it works out the numbers for
every gene:

```python
import numpy as np
import pandas as pd

# A made-up table of 20 people and 200 metabolites, so that this page runs.
# Use a real one instead: table = pd.read_csv("levels.csv", index_col=0)
rng = np.random.default_rng(1)
spread = rng.uniform(0.2, 1, 200)
table = pd.DataFrame(rng.lognormal(sigma=spread, size=(20, 200)))

metabolites = op.Metabolomics.from_pilot(table)
print(metabolites)
```

```text
Metabolomics: 200 features from a pilot, each with its own numbers
  cv: 0.18 to 1.6, typically 0.61
```

The table can be:

- **Your own pilot**, even a small one. See [Use a pilot](pilots.md).
- **A public data set** of the same tissue and method: GEO or recount3 for RNA-seq, CELLxGENE for single cells, MetaboLights or
  Metabolomics Workbench for metabolites, PRIDE for proteins, curatedMetagenomicData for microbes. It is less reliable than your
  own pilot, because labs and patients differ: [plans were off by a factor of 1.6](accuracy.md) on average, not 1.15.

### From a paper: if you care about one or a few features

Papers rarely give a `cv`, but often what you need for it:

| The paper gives | `cv` |
|---|---|
| Mean and SD | SD / mean |
| Mean and standard error (SEM) | SEM x √people / mean |
| Median and quartiles | First s = ln(upper / lower quartile) / 1.35, then √(exp(s²) - 1) |
| SD of log2 values | First s = 0.69 x SD, then the same |

Use the control group's numbers. For example, IL-6 with a median of 2.0 and quartiles of 1.3 and 3.1 pg/ml:

```python
s = np.log(3.1 / 1.3) / 1.35
cv = np.sqrt(np.exp(s**2) - 1)
print(f"{cv:.2f}")
```

```text
0.72
```

For counts, `dispersion` comes from edgeR or DESeq2, which work it out for every gene. That needs a table, so `from_pilot` is
simpler.

### From a public study: if you have no data yet

omnipower comes with the numbers of public studies of blood, skin, liver, gut and spinal fluid. List those that suit you:

```python
print(op.list_references(op.RNASeq, tissue="blood"))
```

```text
RNASeq  SRP071965  blood  74 people   healthy teenagers                       21,109 features  27.3M reads
RNASeq  SRP126583  blood  31 people   healthy people exposed to tuberculosis  19,554 features  22.8M reads
RNASeq  SRP136102  blood  60 people   lupus patients and healthy people       23,669 features  20M reads
RNASeq  SRP062966  blood  117 people  lupus patients and healthy people       20,924 features  96.2M reads
```

They are all "blood", but they are different people, measured by different labs. So plan with each of them:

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

With 20,000 genes 10 simulations are plenty, and much faster than the default 1,000.

Their [power curves](results.md#power-curves) show the same:

![Power against people per group for the four studies. They reach 80% power at 25 to 51 people per group.](img/four-labs.svg)

The answers are far apart, and that is what you should know before you choose one number. Take the study whose people and
methods are most like yours, or the largest answer to be safe. Better, measure ten people of your own and use `from_pilot`.

| Data | Studies | Two labs' plans for one tissue differ |
|---|---|---:|
| `RNASeq` | Blood, skin, liver, rectum | 1.6-fold on average, up to 2.1 |
| `SingleCell` | Five cell types of blood | 1.8-fold, up to 3.1 |
| `Microbiome` | Stool | 1.4-fold, up to 1.7 |
| `Metabolomics` | Stool, blood plasma | 1.5-fold, up to 1.8 |
| `Proteomics` | Blood plasma, spinal fluid | Only one pair to compare |

**What is in a study's numbers**

- For every feature, just what its layer takes, such as `mean` and `dispersion`. Read them with `genes.mean`, `genes.dispersion`
  and `genes.ids`.
- They were worked out from the raw data by `from_pilot`. Averages are those of healthy people, if the study has any. Patients
  and healthy people are kept apart, so their differences don't count as variation.
- They don't tell which features move together, as a table of your own does, so there is no range for `n`. The plans hardly
  suffer: they were 4% apart from plans made with the study's whole table on average, and 28 of 31 were within 10%.
- They say nothing about the effect to expect. [That is your choice](effects.md).
- `study.source` links to the raw data, and `study.license` has its terms. Cite the study if you use it.

`Genotype` has no studies here: take `maf` from a database such as gnomAD.

### From none of these: try a range

If you can't find anything, plan with several values and see how much the answer moves:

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

If the answers are too far apart to decide, a small pilot is worth its cost.

## Which layer?

The name decides how values are spread. You supply how much they vary.

| Your data | Layer | You give |
|---|---|---|
| Bulk RNA-seq read counts | `RNASeq` | `mean`, `dispersion` |
| Single-cell RNA-seq, one cell type | `SingleCell` | `mean` per cell, `dispersion`, `cells` |
| Microbiome read counts | `Microbiome` | `mean`, `log_sd` |
| Metabolites | `Metabolomics` | `cv` |
| Proteins, cytokines | `Proteomics` | `cv` |
| Values already on a log scale, scores | `Normal` | `mean`, `sd` |
| Yes or no, such as a mutation | `Binary` | `p` |
| Genetic variants: 0, 1 or 2 copies | `Genotype` | `maf` |

Two general layers cover anything similar: `Counts` for other counts and `LogNormal` for other positive, skewed
values. `Binary` works only when [comparing groups](groups.md), and `Genotype` only when
[looking for links](variants.md). The others work in both.

## What the numbers mean

All of them describe one feature (a gene, protein, metabolite or microbe) across people of the same group.

| Number | Meaning |
|---|---|
| `mean` | Average count of the feature at your sequencing depth |
| `dispersion` | How much people differ in it, beyond counting noise |
| `cv` | How much people differ in it: standard deviation / mean, before taking logs. 0.6 is 60% |
| `log_sd` | The same for microbes: SD of the natural log. Typical microbes had 1.4 and 1.9 in two gut cohorts |
| `sd` | The same for `Normal`: standard deviation of the values |
| `p` | Share of controls with a yes |
| `maf` | Frequency of the rarer allele, from public databases |

omnipower never guesses these for you, because they differ too much between tissues and cohorts.

!!! warning "Not from QC reports"
    Repeated runs of one pooled sample show how exact the instrument is, not how much people differ. That `cv` is far too small:
    with 0.1 a plan for a 1.5-fold change asks for 3 per group, with 0.6 for 31.

## Naming features

Give a number, or the names:

```python
panel = op.Proteomics(cv=0.6, features=["IL6", "TNF", "CRP"])
```

Here all three have the same `cv`. Or give each its own:

```python
panel = op.Proteomics(cv=[0.9, 0.7, 0.5], features=["IL6", "TNF", "CRP"])
study = op.plan_comparison(panel, fold_changes={"IL6": 1.5})
```

With so few features, say which ones change, as here. The default, 5% of them, would be none.

!!! warning "Common mix-ups"
    - **Already took logs?** Use `Normal`, not `Metabolomics` or `Proteomics`.
    - **Microbes?** Use `Microbiome`, not `Counts`. A published dispersion gives plans that are too small.
    - **Values too low to detect?** See [Missing values and microbes](assays.md).
