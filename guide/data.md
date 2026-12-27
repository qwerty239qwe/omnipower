# Describe your data

Pick the layer named after your data. The name decides how values are spread. You supply how much they vary.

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
values.

```python
import omnipower as op

genes = op.RNASeq(mean=50, dispersion=0.3, features=1000)
microbes = op.Microbiome(mean=1000, log_sd=1.5, features=100)
metabolites = op.Metabolomics(cv=0.6, features=300)
mutation = op.Binary(p=0.2)
```

`Binary` works only when [comparing groups](groups.md), and `Genotype` only when
[looking for links](variants.md). The others work in both.

## What the numbers mean

| Number | Meaning | Where to find it |
|---|---|---|
| `cv` | Standard deviation / mean. 0.6 is 60% | Papers, QC reports, a pilot |
| `mean` | Average count at your sequencing depth | A similar data set |
| `dispersion` | How much true abundance varies between people, beyond counting noise | edgeR or DESeq2 on a similar data set |
| `log_sd` | SD of the natural log of a microbe's abundance. Typical microbes had 1.4 and 1.9 in two gut cohorts | A pilot |
| `p` | Share of controls with a yes | Papers |
| `maf` | Frequency of the rarer allele | Public databases |

omnipower never guesses these for you, because they differ too much between tissues and cohorts. **The best source is a
[pilot table](pilots.md)**, which gives every feature its own numbers.

## Naming features

Give a number, or the names:

```python
panel = op.Proteomics(cv=0.6, features=["IL6", "TNF", "CRP"])
```

One `cv` applies to all. Or give one per feature:

```python
panel = op.Proteomics(cv=[0.9, 0.7, 0.5], features=["IL6", "TNF", "CRP"])
```

!!! warning "Common mix-ups"
    - **Already took logs?** Use `Normal`, not `Metabolomics` or `Proteomics`.
    - **Microbes?** Use `Microbiome`, not `Counts`. A published dispersion gives plans that are too small.
    - **Values too low to detect?** See [Missing values and microbes](assays.md).
