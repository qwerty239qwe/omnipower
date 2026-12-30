# Missing values and microbiome data

Three options describe values that an assay can't measure. Omitting them overestimates the power.

## Values below the detection limit

Proteomics and metabolomics often miss low values. `missing` is their proportion. It matters most for proteins that decrease,
here by a third:

```python
import omnipower as op

for missing in (0, 0.3):
    proteins = op.Proteomics(cv=0.5, missing=missing, features=200)
    study = op.plan_comparison(proteins, fold_change=0.67, changed_fraction=0.1)
    print(missing, f"{study.estimate_power(n=40, simulations=200).power:.0%}")
```

```text
0 79%
0.3 69%
```

The built-in test replaces missing values with half of the lowest measured value, a common choice. With
[pilot data](pilots.md), `missing` is estimated from empty (NaN) cells.

For [correlations](links.md), also set `effect_scale="underlying"`: the effect then refers to the values before any are missing.

!!! note "Values missing at random"
    For lost samples or failed runs, use `dropout` in the plan.

## Absent microbes

`absent` is the proportion of participants without the microbe, regardless of sequencing depth. `mean` and `log_sd` then describe
the carriers.

```python
gut = op.Microbiome(mean=1000, log_sd=1.5, absent=0.4, features=100)
```

Omit it with pilot data, which already include this.

## Compositional data

Reads in a microbiome table add up to a fixed total, so an increase in one microbe makes all others appear to decrease. Set
`compositional=True` if the table contains **all** microbes:

```python
import numpy as np

# Simulated example data; replace with a table of raw counts
rng = np.random.default_rng(1)
abundance = rng.lognormal(mean=rng.normal(5, 1.5, 40), sigma=1.4, size=(20, 40))
taxa = rng.poisson(abundance)

for compositional in (False, True):
    layer = op.Microbiome.from_pilot(taxa, compositional=compositional)
    study = op.plan_comparison(layer, fold_change=10, changed_fraction=0.1)
    fdr = study.estimate_power(n=30, simulations=200).fdr
    print(compositional, f"{fdr:.0%} of findings are false")
```

```text
False 5% of findings are false
True 36% of findings are false
```

A finding counts as false here if the true abundance of the microbe did not change, even though its proportion of the reads did. Such
findings can become very common, and **a larger sample makes this worse, not better**. In real gut data, with a tenfold increase of the
most common microbe, over 90% of findings were false. Possible remedies can be evaluated with a
[custom test](tests.md#custom-tests).

This option is available for group comparisons, not for correlations.
