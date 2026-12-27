# Your first plan

This takes about five minutes. You need Python 3.11 or newer.

## Install

omnipower is not on PyPI yet. Get a copy of the repository, then install it from that folder:

```bash
pip install ./omnipower
```

## The example

You want to compare 200 proteins between patients and controls. You expect some of them to be 50% higher in
patients.

### 1. Describe the data

```python
import omnipower as op

proteins = op.Proteomics(cv=0.5, features=200)
```

`cv` is how much a protein varies between people: the standard deviation divided by the mean. Here 0.5 means 50%.
`features` is how many proteins you measure.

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
```

omnipower made up hundreds of studies, analysed each as you would, and counted what they found.

- **n** is how many patients and controls you need.
- **power** is the share of the 20 changed proteins that such a study finds on average.
- **false discovery rate** is the share of findings that are false.

!!! tip "How many simulations?"
    These pages use 200 to be quick. Leave `simulations` out for a real plan: the default is 1,000.

## Four questions you can ask

Every study answers the same four.

| Question | Method |
|---|---|
| How many people do I need? | `estimate_sample_size(power=0.8)` |
| I can get 30. What are my chances? | `estimate_power(n=30)` |
| How do the chances grow with more people? | `estimate_power_curve(n=[10, 20, 30])` |
| What is the smallest effect I could find with 30? | `estimate_detectable_effect(n=30)` |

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

For the last question, leave the effect out when you plan:

```python
open_study = op.plan_comparison(proteins, changed_fraction=0.1)
result = open_study.estimate_detectable_effect(n=30, simulations=200)
print(f"{result.effect:.2f}-fold")
```

```text
1.60-fold
```

## Next

- [Describe your data](data.md): pick the right layer for your kind of data.
- [Choose an effect](effects.md): the number that matters most.
