# Two groups

For patients against controls, treated against untreated, or any two separate groups of people.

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
  note: every feature was given the same variation, so this is a rough idea. Real ones differ: six data sets needed 1.1 to 2 times as many people. See from_pilot
```

`n` is the number of **cases**. By default there are as many controls.

The note is there because `mean=100, dispersion=0.2` describes 1,000 genes that are all alike. That is fine for a first look.
For a real plan, let omnipower learn each gene from [a table of similar data](data.md#where-do-i-get-the-numbers).

## Which effect?

| Data | Effect | Built-in test |
|---|---|---|
| `Normal` | `cohens_d` | t-test |
| `Metabolomics`, `Proteomics`, `LogNormal` | `fold_change` | t-test on logs |
| `RNASeq`, `Microbiome`, `SingleCell`, `Counts` | `fold_change` | t-test on logs |
| `Binary` | `odds_ratio` | Fisher's exact test |

If features clearly differ in how much they vary, as in any pilot, the t-test is limma's version, which shares information
between features.

!!! warning "`fold_change` is a ratio, not a log"
    Give cases divided by controls. limma, edgeR and DESeq2 report log2 fold changes: turn those into ratios with
    `fold_change=2**log2_fold_change`, so +1 becomes 2 and -1 becomes 0.5. A log2 fold change of +0.5 entered as it is means
    *halved*, and that plan asks for 12 per group where 42 are needed. For a difference between natural logs, use `np.exp`.

!!! warning "Fold changes are about typical values, not averages"
    Use the ratio of medians, or one from a log fold change as above. In one real cohort microbes changed 4-fold typically but
    only 2-fold on average, because a few people had very high values.

## More controls than cases

Patients are often rare and controls easy to find.

```python
rare = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5, ratio=2)
result = rare.estimate_sample_size(method="formula")
print(result.n, "cases and", result.n_controls, "controls")
```

```text
23 cases and 46 controls
```

If you already have your controls, say how many instead: `n_controls=90`.

## You know which features change

```python
panel = op.Proteomics(cv=0.6, features=["IL6", "TNF", "CRP"])
study = op.plan_comparison(panel, fold_changes={"IL6": 1.5, "TNF": 2})
print(f"{study.estimate_power(n=25, simulations=200).power:.0%}")
```

```text
85%
```

CRP is measured and tested too, but does not change.

## Yes or no

How many people do you need if 20% of controls carry a mutation and it is more common in patients?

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

Power for yes/no data goes up and down a little as `n` grows. The note tells you if a slightly larger study would fall
short again.

## Good to know

- **DESeq2 may find more genes** than shown here with the same people. In small trials with 5 to 12 per group it did, but
  roughly 10-20% of its findings were false instead of 5%.
- **Not covered:** more than two groups, and adjusting for age, sex or batch. See [Limits](limits.md).
