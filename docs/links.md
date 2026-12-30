# Cross-omics correlation

For correlations between two sets of measurements, such as gut microbes and metabolites. Every feature of one layer is tested
against every feature of the other. A correlated pair of features is called a **link**.

## Single pair

A metabolite and a cytokine with an expected correlation of 0.4:

```python
import omnipower as op

study = op.plan_correlation(op.Metabolomics(cv=0.6), op.Proteomics(cv=0.4),
                            rho=0.4)
print(study.estimate_sample_size(method="formula"))
```

```text
n = 49 with both measurements
  effect: rho = 0.4
  power: 80.7%, 1 link(s)
  1 test(s), correction: bh, alpha 0.05; assumes no assay noise
  method: formula
```

`rho` is the Spearman correlation. `n` is the number of participants with **both** measurements.

## Two complete layers

30 proteins and 20 metabolites give 600 tests, all included in the multiple testing correction:

```python
proteins = op.Proteomics(cv=0.5, features=30)
metabolites = op.Metabolomics(cv=0.6, features=20)

study = op.plan_correlation(proteins, metabolites, rho=0.5,
                            partner_fraction=0.1)
curve = study.estimate_power_curve(n=[50, 75, 100], simulations=200)
for result in curve.results:
    print(result.n, f"{result.power:.0%}")
```

```text
50 42%
75 79%
100 94%
```

`partner_fraction=0.1` assumes that 10% of the features of the smaller layer have a partner in the other: here, 2 of the 20
metabolites.

## One feature with several partners

`partners` sets the number of features linked to each one, for example a cytokine that correlates with several metabolites:

```python
cytokine = op.Proteomics(cv=0.6)
panel = op.Metabolomics(cv=0.6, features=200)

for partners in (1, 5, 20):
    study = op.plan_correlation(cytokine, panel, rho=0.4, partners=partners)
    print(partners, f"{study.estimate_power(n=80, simulations=200).power:.0%}")
```

```text
1 53%
5 62%
20 78%
```

`partners` is an assumption, like `rho`. It can be based on:

- **Published studies.** If they found about 10, use 10 as a rough estimate.
- **The smallest relevant number,** for example "at least 5 links are needed to justify the study".
- **A range of values,** as above.

!!! tip "If uncertain, choose a low value"
    It gives a larger, more conservative sample size. This can be much larger than needed: in two real gut cohorts, one partner
    each gave about 155 participants where 100 to 110 were enough.

## Named pairs

```python
study = op.plan_correlation(
    op.Normal(features=["IL6", "TNF", "CRP"]),
    op.Normal(features=["lactate", "citrate"]),
    pairs={("IL6", "lactate"): 0.5, ("CRP", "citrate"): -0.3},
)
result = study.estimate_power(n=80, cutoffs=[0.3, 0.5], simulations=200)
for cutoff in (0.3, 0.5):
    print(cutoff, f"{result.at(cutoff).power:.0%}")
```

```text
0.3 82%
0.5 99%
```

`cutoffs` reports the power for several strengths at once: all links of at least 0.3, and those of at least 0.5.

## Measurement error

Assay noise weakens the measured correlation. If the reliability of the assays is known, specify which correlation `rho` refers to:

```python
for scale in ("underlying", "observed"):
    study = op.plan_correlation(op.Normal(), op.Normal(), rho=0.4,
                                reliability=(0.8, 0.6), effect_scale=scale)
    print(scale, study.estimate_sample_size(method="formula").n)
```

```text
underlying 103
observed 49
```

- **`"underlying"`**: the true correlation is 0.4, and noise hides part of it.
- **`"observed"`**: the measured correlation is 0.4. Correlations from similar published studies are usually of this type.

`reliability` is the proportion of the variation that is signal, for each layer. It can be estimated from repeated or QC samples.

For counts, `rho` is always the correlation of the true abundances. Confirm this with `effect_scale="underlying"`:

```python
microbes = op.Microbiome(mean=1000, log_sd=1.5, features=20)
study = op.plan_correlation(microbes, metabolites, rho=0.5,
                            partner_fraction=0.1, effect_scale="underlying")
print(f"{study.estimate_power(n=100, simulations=200).power:.0%}")
```

```text
92%
```

## Analysis of the collected data

Standard p-values for Spearman correlations (scipy, pandas) are too small in the extreme range that large panels rely on. The
error is much larger if both features contain many repeated values, such as zeros or binary values. omnipower plans with
corrected p-values, so use the same ones in the analysis:

```python
import numpy as np
from scipy.stats import false_discovery_control

rng = np.random.default_rng(1)
# participants x features; half of the values are zero
microbes = np.maximum(rng.normal(size=(40, 50)), 0)
metabolites = np.maximum(rng.normal(size=(40, 30)), 0)
metabolites[:, 0] = microbes[:, 0] + rng.normal(size=40) / 4

rho, p = op.spearman_test(microbes, metabolites)
found = false_discovery_control(p.ravel()).reshape(p.shape) < 0.05
for i, j in np.argwhere(found):
    print(f"microbe {i}, metabolite {j}: rho {rho[i, j]:.2f}, p {p[i, j]:.1g}")
```

```text
microbe 0, metabolite 0: rho 0.66, p 7e-06
```

Both tables must list the same participants in the same order. pandas tables with different row names are rejected.

If only the correlations are available, `op.spearman_p(rho, n)` returns p-values, but without a correction for repeated values.

!!! warning "Correlation is not causation"
    Diet, age, batch or cell composition can link two layers without a direct connection. A larger sample does not solve this.
