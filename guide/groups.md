# Two-group comparison

For patients and controls, treated and untreated participants, or any two independent groups.

```python
import omnipower as op

genes = op.RNASeq(mean=100, dispersion=0.2, features=1000)
study = op.plan_comparison(genes, fold_change=2, changed_fraction=0.05)
print(study.estimate_power(n=15, simulations=200))
```

```text
n = 15 cases and 15 controls
  effect: fold change = 2
  power: 67.8% (95% CI 66.8% to 68.9%), 50 changed feature(s)
  false discovery rate: 4.4%
  1000 test(s), correction: bh, alpha 0.05; t-test
  method: simulation, 200 simulated studies
  note: all features have identical variation, which underestimates the sample size: in six real datasets, 1.1 to 2 times as many participants were needed. See from_pilot
```

`n` is the number of **cases**. By default the number of controls is the same.

The note appears because `mean=100, dispersion=0.2` assigns identical parameters to 1,000 genes. This is sufficient for a first
estimate. For a final plan, estimate the parameters of each gene from [existing data](data.md#sources-of-input-values).

## Effect sizes and tests

| Data | Effect | Built-in test |
|---|---|---|
| `Normal` | `cohens_d` | t-test |
| `Metabolomics`, `Proteomics`, `LogNormal` | `fold_change` | t-test on logs |
| `RNASeq`, `Microbiome`, `SingleCell`, `Counts` | `fold_change` | t-test on logs |
| `Binary` | `odds_ratio` | Fisher's exact test |

If features clearly differ in variability, as in any pilot, limma's moderated t-test is used, which shares information between
features.

!!! warning "`fold_change` is a ratio, not a log"
    Specify cases divided by controls. limma, edgeR and DESeq2 report log2 fold changes: convert them with
    `fold_change=2**log2_fold_change`, so +1 becomes 2 and -1 becomes 0.5. A log2 fold change of +0.5 entered directly means
    *halved*, and that plan gives 12 per group where 42 are needed. For a difference between natural logs, use `np.exp`.

!!! warning "Fold changes refer to typical values, not averages"
    Use the ratio of medians, or a converted log fold change as above. In one real cohort microbes changed 4-fold typically but
    only 2-fold on average, because a few participants had very high values.

## Unequal group sizes

If controls are easier to recruit than patients, `ratio` sets the number of controls per case:

```python
rare = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5, ratio=2)
result = rare.estimate_sample_size(method="formula")
print(result.n, "cases and", result.n_controls, "controls")
```

```text
23 cases and 46 controls
```

For a fixed number of available controls, use `n_controls=90` instead.

## Named features

```python
panel = op.Proteomics(cv=0.6, features=["IL6", "TNF", "CRP"])
study = op.plan_comparison(panel, fold_changes={"IL6": 1.5, "TNF": 2})
print(f"{study.estimate_power(n=25, simulations=200).power:.0%}")
```

```text
85%
```

CRP is measured and tested as well, but does not change.

## Binary data

Sample size for a mutation that 20% of controls carry and that is more common in patients:

```python
mutation = op.plan_comparison(op.Binary(p=0.2), odds_ratio=2.5)
print(mutation.estimate_sample_size(method="formula"))
```

```text
n = 103 cases and 103 controls
  effect: odds ratio = 2.5
  power: 80.1%, 1 changed feature(s)
  1 test(s), correction: bh, alpha 0.05; Fisher's exact test
  method: formula
```

Power for binary data fluctuates slightly as `n` increases. A note appears if a slightly larger study would fall below the
target again.

## Notes

- **DESeq2 may detect more genes** than estimated here for the same sample size. In small trials with 5 to 12 per group it did, but
  approximately 10-20% of its findings were false instead of 5%.
- **Not supported:** more than two groups, and adjustment for age, sex or batch. See [Limitations](limits.md).
