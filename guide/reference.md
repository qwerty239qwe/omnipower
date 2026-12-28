# Reference

Every class and function has a page with its arguments, their types and defaults, and an example. In Python,
`help(op.plan_comparison)` shows the same text.

```python
import omnipower as op
```

## Plan a study

| Name | For |
|---|---|
| [`plan_comparison`](api/plan_comparison.md) | Two groups, or the same people twice |
| [`plan_correlation`](api/plan_correlation.md) | Links between two sets of measurements, or variants and one |
| [`plan_score`](api/plan_score.md) | Does a polygenic score predict a trait or disease? |

## Ask and read

| Name | For |
|---|---|
| [`Study`](api/Study.md) | What the plans return: ask it for a sample size, the power, a curve or the smallest effect |
| [`Result`](api/Result.md) | The answer: n, power, false discovery rate, notes. `summarize()` writes it out for an application |
| [`PowerCurve`](api/PowerCurve.md) | The power at several sizes, to draw with `plot()` or turn into a table |
| [`CutoffResult`](api/CutoffResult.md) | The power for links of one strength |

## Describe your data

| Name | For |
|---|---|
| [`RNASeq`](api/RNASeq.md) | Bulk RNA-seq read counts |
| [`SingleCell`](api/SingleCell.md) | Single-cell RNA-seq of one cell type |
| [`Microbiome`](api/Microbiome.md) | Read counts per microbe |
| [`Metabolomics`](api/Metabolomics.md) | Metabolite levels |
| [`Proteomics`](api/Proteomics.md) | Protein and cytokine levels |
| [`Normal`](api/Normal.md) | Scores, and values on a log scale |
| [`Binary`](api/Binary.md) | Yes or no |
| [`Genotype`](api/Genotype.md) | Genetic variants: 0, 1 or 2 copies |
| [`PolygenicScore`](api/PolygenicScore.md) | One score per person from many variants |
| [`Counts`](api/Counts.md) | Any other counts |
| [`LogNormal`](api/LogNormal.md) | Any other positive, skewed values |
| [`list_references`](api/list_references.md) | Public studies to start from if you have no data yet |
| [`Reference`](api/Reference.md) | One of those studies |

## Effects and tests

| Name | For |
|---|---|
| [`shrink_effects`](api/shrink_effects.md) | Correct effects that were reported because they were significant |
| [`spearman_test`](api/spearman_test.md) | Correlate two tables, with p-values that suit large panels |
| [`spearman_p`](api/spearman_p.md) | The same p-values from correlations you already have |

Everything that describes data also has `from_pilot`, which learns the numbers from a table, except for `PolygenicScore`.
