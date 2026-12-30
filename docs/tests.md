# Tests and corrections

## Multiple testing correction

Among 1,000 features without a difference, about 50 reach p < 0.05 by chance. A correction limits the frequency of such false
positives on average over many studies. A single study can still exceed the limit. The default, `"bh"`, suits most omics studies.

| `correction` | Keeps this at or below `alpha` | Recommended use |
|---|---|---|
| `"bh"` | Average proportion of findings that are false (false discovery rate). A study without findings counts as 0 | Exploratory studies of many features (default) |
| `"by"` | The same, under any dependence between features | Stricter control |
| `"holm"` | Probability of any false finding | Every finding must be reliable |
| `"bonferroni"` | The same, simpler and stricter | Plans that use the [formula](methods.md) |
| `None` | Nothing | A single test, or a correction applied elsewhere |

`alpha` is 0.05 by default. It is the target of the correction, which is reached only if the p-values are correct. The rate observed
in the simulated studies is `result.fdr`, which can be far higher: 36% in [this example](assays.md#compositional-data) of
microbiome data. If no feature differs, every finding is false, and `fdr` is the probability of any finding.

```python
import omnipower as op

proteins = op.Proteomics(cv=0.5, features=100)
for correction in ("bh", "holm"):
    study = op.plan_comparison(proteins, fold_change=1.5, changed_fraction=0.1,
                               correction=correction)
    result = study.estimate_power(n=30, simulations=200)
    print(correction, f"{result.power:.0%}")
```

```text
bh 57%
holm 37%
```

A function that converts p-values to adjusted p-values is also accepted:

```python
def strict(p_values):
    return (p_values * 1000).clip(0, 1)

study = op.plan_comparison(proteins, fold_change=1.5, correction=strict)
```

## Custom tests

Plan with the analysis that the study will use. For group comparisons, supply a function that takes cases and controls and returns
a p-value for each feature:

```python
from scipy.stats import mannwhitneyu

def rank_test(cases, controls):
    return {name: mannwhitneyu(cases[name], controls[name]).pvalue
            for name in cases}

study = op.plan_comparison(op.Proteomics(cv=0.6, features=20), fold_change=2,
                           changed_fraction=0.1, test=rank_test)
print(f"{study.estimate_power(n=20, simulations=200).power:.0%}")
```

```text
72%
```

For correlations, the function also receives the pairs to test:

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

- **Pairs:** the same position in `cases` and `controls` is the same pair, and `cases` contains the changed half.
- **Control arm:** each feature is a table of participants x (before, after).
- **Missing values:** the test receives NaN.
- **Gene sets:** with `gene_sets`, return `{set name: p-value}`.
- **Speed:** the test runs once per simulated study. For slow tests, start with `simulations=200`.
