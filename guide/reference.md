# API reference

Every class and function has a page with its arguments, their types and defaults, and an example. The same text is available in
Python, for example with `help(op.plan_comparison)`.

```python
import omnipower as op
```

## Study plans

| Name | Purpose |
|---|---|
| [`plan_comparison`](api/plan_comparison.md) | Comparison of two groups, or of paired measurements |
| [`plan_correlation`](api/plan_correlation.md) | Correlation between two sets of measurements, or genetic association |
| [`plan_score`](api/plan_score.md) | Prediction of a trait or disease by a polygenic score |

## Estimates and results

| Name | Purpose |
|---|---|
| [`Study`](api/Study.md) | Returned by the plans. Estimates the sample size, power, power curve or smallest detectable effect |
| [`Result`](api/Result.md) | Sample size, power, false discovery rate and notes. `summarize()` describes it in full sentences |
| [`PowerCurve`](api/PowerCurve.md) | Power at several sample sizes, as a plot or table |
| [`CutoffResult`](api/CutoffResult.md) | Power for links of a given strength |

## Data layers

| Name | Purpose |
|---|---|
| [`RNASeq`](api/RNASeq.md) | Bulk RNA-seq read counts |
| [`SingleCell`](api/SingleCell.md) | Single-cell RNA-seq of one cell type |
| [`Microbiome`](api/Microbiome.md) | Microbiome read counts |
| [`Metabolomics`](api/Metabolomics.md) | Metabolite levels |
| [`Proteomics`](api/Proteomics.md) | Protein and cytokine levels |
| [`Normal`](api/Normal.md) | Scores and log-transformed values |
| [`Binary`](api/Binary.md) | Binary data |
| [`Genotype`](api/Genotype.md) | Genetic variants: 0, 1 or 2 copies |
| [`PolygenicScore`](api/PolygenicScore.md) | Polygenic scores |
| [`Counts`](api/Counts.md) | Other counts |
| [`LogNormal`](api/LogNormal.md) | Other positive, skewed values |
| [`list_references`](api/list_references.md) | List of public reference datasets |
| [`Reference`](api/Reference.md) | One reference dataset |

All layers except `PolygenicScore` have `from_pilot`, which estimates their parameters from a table.

## Effects and tests

| Name | Purpose |
|---|---|
| [`shrink_effects`](api/shrink_effects.md) | Correction of published effects for selection by significance |
| [`spearman_test`](api/spearman_test.md) | Correlations between two tables, with p-values suited to large panels |
| [`spearman_p`](api/spearman_p.md) | The same p-values for existing correlations |
