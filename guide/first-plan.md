# Your first plan

This takes about five minutes. You need Python 3.11 or newer.

## Install

omnipower is not on PyPI yet, so get a copy of the repository first. Then add it to your
[uv](https://docs.astral.sh/uv/) project, with the path to that copy:

```bash
uv add path/to/omnipower pandas matplotlib
```

Or use pip:

```bash
python -m pip install path/to/omnipower pandas matplotlib
```

pandas and matplotlib are optional. Some examples in this guide use them for tables and plots.

## The example

You want to compare 200 proteins between patients and controls. You expect some of them to be 50% higher in
patients.

### 1. Describe the data

```python
import omnipower as op

proteins = op.Proteomics(cv=0.5, features=200)
```

This object stands for your whole data set: what 200 proteins look like in controls. `features` is how many proteins you
measure. `cv` is how much people differ in each of them: the standard deviation divided by the mean. Here 0.5 means 50%.

One `cv` for all 200 proteins is a shortcut for a first try. Real proteins differ, so a real plan starts from a table of
similar data. [Where do I get the numbers?](data.md#where-do-i-get-the-numbers) shows how.

### 2. Describe the study

```python
study = op.plan_comparison(proteins, fold_change=1.5, changed_fraction=0.1)
```

A `fold_change` of 1.5 means 50% higher. `changed_fraction=0.1` says that 10% of the proteins differ. You don't have
to know which ones.

### 3. Ask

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
  note: every feature was given the same variation, so this is a rough idea. Real ones differ: six data sets needed 1.1 to 2 times as many people. See from_pilot
```

omnipower made up hundreds of studies, analysed each as you would, and counted what they found.

- **n** is per group: 40 patients and 40 controls, so 80 people in total.
- **power** is the share of the 20 changed proteins that such a study finds on average.
- **false discovery rate** is the share of findings that were false, on average.
- **note** repeats the shortcut from step 1: all 200 proteins got the same `cv`.

!!! tip "How many simulations?"
    These pages use 200 to be quick. Leave `simulations` out for a real plan: the default is 1,000.

## Four questions you can ask

| Question | Method |
|---|---|
| How many people do I need? | `estimate_sample_size(power=0.8)` |
| I can get 30 per group. What are my chances? | `estimate_power(n=30)` |
| How do the chances grow with more people? | `estimate_power_curve(n=[10, 20, 30])` |
| What is the smallest effect I could find with 30 per group? | `estimate_detectable_effect(n=30)` |

!!! warning "`n` is per group, not the total"
    If you can get 30 people altogether, ask for `n=15`. Here the power is then 11%, and not the 59% of 30 per group. With
    [more controls than cases](groups.md#more-controls-than-cases) `n` counts the cases, and for
    [pairs](before-after.md) it counts pairs.

A curve is often more useful than one number, because it shows what a few more people would bring:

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

`curve.plot()` draws it. See [Power curves](results.md#power-curves).

The first three need a plan with an effect. For the last question, leave the effect out:

```python
open_study = op.plan_comparison(proteins, changed_fraction=0.1)
result = open_study.estimate_detectable_effect(n=30, simulations=200)
print(f"{result.effect:.2f}-fold")
```

```text
1.60-fold
```

## Next

- [Describe your data](data.md): what an object stands for, and where to get its numbers.
- [Choose an effect](effects.md): the number that matters most.
- [Write it up](results.md#write-it-up): `summarize()` puts the answer into full sentences for an application.
