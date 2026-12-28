# Links between omics

For questions like "which gut microbes go with which metabolites?" Every feature of one layer is tested against every
feature of the other.

## One pair

A metabolite and a cytokine with an expected correlation of 0.4:

```python
import omnipower as op

study = op.plan_correlation(op.Metabolomics(cv=0.6), op.Proteomics(cv=0.4), rho=0.4)
print(study.estimate_sample_size(method="formula"))
```

```text
n = 49 with both measurements
  effect: rho = 0.4
  power: 80.7%, 1 link(s)
  1 test(s), correction: bh, alpha 0.05; assumes no assay noise
  method: formula
```

`rho` is the Spearman correlation. `n` counts people with **both** measurements.

## Two whole layers

30 proteins against 20 metabolites makes 600 tests, and omnipower corrects for all of them:

```python
proteins = op.Proteomics(cv=0.5, features=30)
metabolites = op.Metabolomics(cv=0.6, features=20)

study = op.plan_correlation(proteins, metabolites, rho=0.5, partner_fraction=0.1)
curve = study.estimate_power_curve(n=[50, 75, 100], simulations=200)
for result in curve.results:
    print(result.n, f"{result.power:.0%}")
```

```text
50 42%
75 79%
100 94%
```

`partner_fraction=0.1` says that 10% of the smaller layer have a partner in the other: here, 2 of the 20 metabolites.

## One feature, several partners

A cytokine may go with ten metabolites, not one. Say so with `partners`:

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

Nobody knows `partners` beforehand. It is an assumption, like `rho`:

- **Published studies.** If they found about 10, use 10, and treat it as rough.
- **The least worth finding.** "This is worth doing if there are at least 5."
- **A range**, as above.

!!! tip "If unsure, guess low"
    It gives a larger, safer study. It can be much larger than needed: in two real gut cohorts, one partner each asked for
    about 155 people where 100 to 110 were enough.

## Named links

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

`cutoffs` asks about several strengths at once: all links of at least 0.3, and those of at least 0.5.

## True or measured correlation?

Lab noise makes a real link look weaker. If you know how reliable your assays are, say which correlation you mean:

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

- **`"underlying"`**: the real link is 0.4, and noise hides part of it.
- **`"observed"`**: 0.4 is what gets measured. A correlation from a similar published study is usually this.

`reliability` is the share of the variation that is signal, for each layer. Repeated or QC samples tell you.

For counts, `rho` is always the correlation of the true abundances. Confirm that with `effect_scale="underlying"`:

```python
microbes = op.Microbiome(mean=1000, log_sd=1.5, features=20)
study = op.plan_correlation(microbes, metabolites, rho=0.5, partner_fraction=0.1,
                            effect_scale="underlying")
print(f"{study.estimate_power(n=100, simulations=200).power:.0%}")
```

```text
92%
```

## Test your real data the same way

The usual p-values for Spearman correlations (scipy, pandas) are too small when they are very small, which is where large
panels need them. It gets much worse when both features repeat a value many times, such as zero, or yes and no. omnipower plans
with corrected ones, so use them for the analysis too:

```python
import numpy as np
from scipy.stats import false_discovery_control

rng = np.random.default_rng(1)
microbes = np.maximum(rng.normal(size=(40, 50)), 0)         # your tables: people x features
metabolites = np.maximum(rng.normal(size=(40, 30)), 0)      # here half of the values are zero
metabolites[:, 0] = microbes[:, 0] + rng.normal(size=40) / 4

rho, p = op.spearman_test(microbes, metabolites)
found = false_discovery_control(p.ravel()).reshape(p.shape) < 0.05
for i, j in np.argwhere(found):
    print(f"microbe {i}, metabolite {j}: rho {rho[i, j]:.2f}, p {p[i, j]:.1g}")
```

```text
microbe 0, metabolite 0: rho 0.66, p 7e-06
```

Both tables must list the same people in the same order. pandas tables whose row names disagree are refused.

If you only have correlations, `op.spearman_p(rho, n)` gives p-values, but it can't know about repeated values.

!!! warning "A link is not a cause"
    Diet, age, batch or cell mix can link two layers without a direct connection. More people won't fix that.
