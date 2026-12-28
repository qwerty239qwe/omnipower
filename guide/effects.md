# Choose an effect

The effect is how big a difference or link you want to be able to find. It moves the answer more than anything else,
and no software can choose it for you.

Ask: **what is the smallest effect that would still matter?** Plan for that.

| Study | Effect | Example |
|---|---|---|
| Counts, metabolites, proteins | `fold_change` | 1.5 is 50% higher, 0.5 is halved |
| Bell-shaped values | `cohens_d` | 0.5 is half a standard deviation |
| Yes or no | `odds_ratio` | 2 doubles the odds |
| Links between two layers | `rho` | 0.4 is a moderate correlation |
| Genetic variants | `beta` | 0.3 SDs per copy of the variant |

A fold change is a ratio, cases divided by controls. **From a log2 fold change, as limma or DESeq2 report it, use `2**logFC`**:
+1 is 2, and -1 is 0.5.

## See how much it matters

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

Put a small table like this in your application. It is more honest than a single number.

## Don't copy effects from a paper as they are

Papers report the effects that reached significance, and those are too large on average. A plan built on them is too
small. In our checks on real data, a plan promised 40% power for microbes that a new study never found again.

`shrink_effects` corrects for this. Give it the effects (ratios again, not logs), their p-values, and the cutoff the paper used:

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

IL6 was far below the cutoff and changes little. TNF only just made it, and less than half of its increase is left.

- `p_values` are the original ones, not adjusted for multiple testing.
- `cutoff` is the largest p-value that would have been reported: 0.05 / number of tests for Bonferroni, or about the
  largest p-value among the findings for a false discovery rate.

### Plan with both

Neither set of effects is the truth, so plan with the reported and the corrected ones, and show both. In
[simulated discoveries](accuracy.md#when-shrinking-helps), what mattered most was how strong that study was:

| The study you take effects from | Reported effects | Corrected effects |
|---|---|---|
| Small: it found less than half of the real effects | From 10% too large to more than double | Mostly closer, but off by up to 40% either way |
| Large: it found nearly all of them | At most 10% too large | Up to 15% too small |

You rarely know which one you have. Many significant features hint at a strong study, but can't prove it: a large study
of a rare signal finds few features and hardly exaggerates them.

It corrects for the cutoff only. If a paper also picked the best of several variants, models or time points, its effects
are larger still.

## The other guess: how many features change

With many features you also say how many are affected: `changed_fraction` for groups, `partner_fraction` and `partners`
for links. **If unsure, guess low.** Fewer real effects make each one harder to find, so a low guess gives a larger,
safer study. That holds for corrections that adapt to what is found, like the default. With `"bonferroni"` it makes no difference.
