# Tests and corrections

## Many tests at once

If you test 1,000 features that don't differ at p < 0.05, about 50 look significant by luck. A correction limits how often that
happens, on average over many studies. A single study can still be unlucky. The default, `"bh"`, suits most omics studies.

| `correction` | Keeps this at or below `alpha` | Use it when |
|---|---|---|
| `"bh"` | The average share of findings that are false. A study that finds nothing counts as 0 | Exploring many features (default) |
| `"by"` | The same, under any dependence | You want to be stricter |
| `"holm"` | The chance of even one false finding | Every finding must stand |
| `"bonferroni"` | The same, simpler and stricter | You want the [formula](methods.md) |
| `None` | Nothing | You have one test, or correct elsewhere |

`alpha` is 0.05 unless you change it. It is what the correction aims for, and it only gets there if the p-values are right. What the
simulated studies really gave is `result.fdr`, which can be far higher: 36% in
[this example](assays.md#reads-are-shares-of-a-total) of microbes. If nothing differs at all, every
finding is false, and `fdr` is the chance of finding anything.

```python
import omnipower as op

proteins = op.Proteomics(cv=0.5, features=100)
for correction in ("bh", "holm"):
    study = op.plan_comparison(proteins, fold_change=1.5, changed_fraction=0.1,
                               correction=correction)
    print(correction, f"{study.estimate_power(n=30, simulations=200).power:.0%}")
```

```text
bh 57%
holm 37%
```

You can also pass a function that turns p-values into adjusted p-values:

```python
def strict(p_values):
    return (p_values * 1000).clip(0, 1)

study = op.plan_comparison(proteins, fold_change=1.5, correction=strict)
```

## Your own test

Plan with the analysis you will really use. For groups, write a function that takes cases and controls and returns a
p-value for each feature:

```python
from scipy.stats import mannwhitneyu

def rank_test(cases, controls):
    return {name: mannwhitneyu(cases[name], controls[name]).pvalue for name in cases}

study = op.plan_comparison(op.Proteomics(cv=0.6, features=20), fold_change=2,
                           changed_fraction=0.1, test=rank_test)
print(f"{study.estimate_power(n=20, simulations=200).power:.0%}")
```

```text
72%
```

For links, it also gets the pairs to test:

```python
from scipy.stats import pearsonr

def pearson(x, y, pairs):
    return {(a, b): pearsonr(x[a], y[b]).pvalue for a, b in pairs}

study = op.plan_correlation(op.Normal(), op.Normal(), rho=0.4, test=pearson)
print(f"{study.estimate_power(n=50, simulations=200).power:.0%}")
```

```text
85%
```

- **Pairs:** position 5 in `cases` and in `controls` is the same pair, and `cases` holds the changed half.
- **Control arm:** each feature is a table of people x (before, after).
- **Missing values:** your test sees NaN.
- **Gene sets:** with `gene_sets`, return `{set name: p-value}`.
- Your own test runs once per simulated study, so a slow one takes a while. A first look with `simulations=200` helps.
