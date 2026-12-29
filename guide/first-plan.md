# Getting started

## Installation

Requires Python 3.11 or later. omnipower is not on PyPI yet, so install it from a local copy of the repository. In a
[uv](https://docs.astral.sh/uv/) project:

```bash
uv add path/to/omnipower pandas matplotlib
```

Or with pip:

```bash
python -m pip install path/to/omnipower pandas matplotlib
```

pandas and matplotlib are optional. Some examples in this guide use them for tables and plots.

## Example

A study compares 200 proteins between patients and controls. Some of them are expected to be 1.5-fold higher in patients.

### 1. Describe the data

```python
import omnipower as op

proteins = op.Proteomics(cv=0.5, features=200)
```

The object represents the complete dataset. `features` is the number of proteins, and `cv` is the coefficient of variation of
each protein between participants: the standard deviation divided by the mean, here 50%.

A single `cv` for all 200 proteins is a simplification for a first estimate. Real proteins differ in variability, so a final
plan should use existing data. See [Sources of input values](data.md#sources-of-input-values).

### 2. Define the study

```python
study = op.plan_comparison(proteins, fold_change=1.5, changed_fraction=0.1)
```

A `fold_change` of 1.5 is a 50% increase. `changed_fraction=0.1` assumes that 10% of the proteins differ. They don't need to be
specified.

### 3. Estimate the sample size

```python
print(study.estimate_sample_size(power=0.8, simulations=200))
```

```text
n = 40 cases and 40 controls
  effect: fold change = 1.5
  power: 81.8% (95% CI 80.5% to 83.1%), 20 changed feature(s)
  false discovery rate: 4.6%
  200 test(s), correction: bh, alpha 0.05; t-test
  method: simulation, 200 simulated studies
  note: all features have identical variation, which underestimates the sample size: in six real datasets, 1.1 to 2 times as many participants were needed. See from_pilot
```

omnipower simulated many studies, analysed each one, and counted the detected proteins.

- **n** is the number per group: 40 patients and 40 controls, 80 participants in total.
- **power** is the average proportion of the 20 changed proteins that are detected.
- **false discovery rate** is the average proportion of detected proteins that are false positives.
- **note** refers to the simplification in step 1: all 200 proteins have the same `cv`.

!!! tip "Number of simulations"
    The examples in this guide use 200 simulations for speed. Omit `simulations` for a final plan: the default is 1,000.

## Available estimates

| Estimate | Method |
|---|---|
| Sample size for a given power | `estimate_sample_size(power=0.8)` |
| Power for a given sample size | `estimate_power(n=30)` |
| Power across sample sizes | `estimate_power_curve(n=[10, 20, 30])` |
| Smallest detectable effect for a given sample size | `estimate_detectable_effect(n=30)` |

!!! warning "`n` is per group, not the total"
    For 30 participants in total, use `n=15`. In this example the power is then 11%, compared with 59% for 30 per group. With
    [unequal group sizes](groups.md#unequal-group-sizes) `n` is the number of cases, and in [paired designs](before-after.md)
    the number of pairs.

A power curve shows the benefit of additional participants:

```python
curve = study.estimate_power_curve(n=[10, 20, 30, 40, 50], simulations=200)
for result in curve.results:
    print(result.n, f"{result.power:.0%}")
```

```text
10 3%
20 26%
30 59%
40 81%
50 92%
```

`curve.plot()` draws the curve. See [Power curves](results.md#power-curves).

The first three estimates require an effect size. For the smallest detectable effect, omit it:

```python
open_study = op.plan_comparison(proteins, changed_fraction=0.1)
result = open_study.estimate_detectable_effect(n=30, simulations=200)
print(f"{result.effect:.2f}-fold")
```

```text
1.60-fold
```

## Next steps

- [Input data](data.md): data layers and sources of their values
- [Effect sizes](effects.md): the assumption with the largest influence on the result
- [Written summary](results.md#written-summary): `summarize()` describes a plan in full sentences for an application
