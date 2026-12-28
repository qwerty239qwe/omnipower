# How many people does your omics study need?

omnipower is a Python package that answers this before you collect a single sample. Describe your data,
say what you hope to find, and ask.

```python
import omnipower as op

study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
print(study.estimate_sample_size(power=0.8, method="formula"))
```

```text
n = 31 cases and 31 controls
  effect: fold change = 1.5
  power: 80.9%, 1 changed feature(s)
  1 test(s), correction: bh, alpha 0.05; t-test
  method: formula
```

Here `op.Proteomics(cv=0.6)` stands for one protein whose level varies by 60% between people. To have an 80% chance of finding that
it is 50% higher in patients, you need about 31 patients and 31 controls. For all proteins at once, start from
[a table of similar data](data.md#where-do-i-get-the-numbers).

[Make your first plan](first-plan.md){ .md-button .md-button--primary }
[See how accurate it is](accuracy.md){ .md-button }

## What do you want to find?

| Your question | Example | Go to |
|---|---|---|
| What differs between patients and controls? | Genes in psoriasis and healthy skin | [Two groups](groups.md) |
| What changes within the same people? | Metabolites before and after a diet | [Before and after](before-after.md) |
| Which pathways differ? | Interferon genes in patients and controls | [Pathways](pathways.md) |
| Which features of two omics layers go together? | Gut microbes and blood metabolites | [Links between omics](links.md) |
| Which variants affect a molecule? | Variants and protein levels | [Genetic variants](variants.md) |
| Does a polygenic score predict a trait? | A score for LDL in a new cohort | [Polygenic scores](scores.md) |
| What differs in one cell type? | B cells of patients and controls | [Single cells](single-cells.md) |

They all work the same way, so once you know one you know the others.

## What it covers

Bulk and single-cell RNA-seq, microbiome, metabolomics, proteomics, genotypes, yes/no data such as mutations,
and any measurement that is roughly bell-shaped. You can start from published numbers or
[from your own pilot table](pilots.md).

!!! note "Early version"
    This is version 0.1. Read [Limits](limits.md) before you base a grant or an ethics application on it.
