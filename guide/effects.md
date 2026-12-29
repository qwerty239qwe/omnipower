# Effect sizes

The effect size is the difference or correlation that the study should be able to detect. It influences the result more than any
other input, and it must be chosen by the investigator: use **the smallest effect that is still scientifically relevant**.

| Study | Effect | Example |
|---|---|---|
| Counts, metabolites, proteins | `fold_change` | 1.5 is a 50% increase, 0.5 a 50% decrease |
| Normally distributed values | `cohens_d` | 0.5 is half a standard deviation |
| Binary data | `odds_ratio` | 2 doubles the odds |
| Correlation between two layers | `rho` | 0.4 is a moderate correlation |
| Genetic variants | `beta` | 0.3 SDs per copy of the variant |

A fold change is a ratio, cases divided by controls. **Convert log2 fold changes, as reported by limma or DESeq2, with
`2**logFC`**: +1 becomes 2, and -1 becomes 0.5.

## Sensitivity to the effect size

```python
import omnipower as op

for fold_change in (1.3, 1.5, 2.0):
    study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=fold_change)
    print(fold_change, study.estimate_sample_size(method="formula").n)
```

```text
1.3 72
1.5 31
2.0 12
```

Reporting several effect sizes in an application is more transparent than a single number.

## Published effect sizes

Published effects are selected for significance and are too large on average, so plans based on them are too small. In one
validation on real data, a plan predicted 40% power for microbes that a new study never detected again.

`shrink_effects` corrects for this selection. It needs the effects (as ratios, not logs), their p-values, and the significance
cutoff of the publication:

```python
corrected = op.shrink_effects(
    fold_changes={"IL6": 2.0, "TNF": 1.8},
    p_values={"IL6": 1e-7, "TNF": 4e-5},
    cutoff=5e-5,
)
for name, fold_change in corrected.items():
    print(name, round(fold_change, 2))
```

```text
IL6 1.83
TNF 1.3
```

IL6 was far below the cutoff and changes little. TNF was just below it and loses more than half of its increase.

- `p_values` are the original values, not adjusted for multiple testing.
- `cutoff` is the largest p-value that would have been reported: 0.05 / number of tests for Bonferroni, or approximately the
  largest p-value among the significant results for a false discovery rate.

### Reported and corrected effects

Neither set of effects is exact, so plan with both and report both. In
[simulated discovery studies](accuracy.md#when-correction-helps), the power of the original study mattered most:

| Original study | Reported effects | Corrected effects |
|---|---|---|
| Low power: detected less than half of the real effects | From 10% too large to more than double | Mostly closer, but up to 40% off in either direction |
| High power: detected nearly all of them | At most 10% too large | Up to 15% too small |

The power of the original study is rarely known. Many significant features suggest high power but don't prove it: a large study of
a rare signal finds few features and hardly exaggerates them.

The correction covers the significance cutoff only. If a publication also selected the best of several variants, models or time
points, its effects are still too large.

## Proportion of affected features

Studies of many features also need the proportion that is affected: `changed_fraction` for group comparisons, `partner_fraction`
and `partners` for correlations. **If uncertain, choose a low value.** With fewer real effects each one is harder to detect, so the
estimated sample size is larger and more conservative. This applies to corrections that adapt to the results, such as the default. With
`"bonferroni"` it makes no difference.
