# Missing values and microbes

Instruments don't see everything. Three options describe how, and leaving them out makes plans too hopeful.

## Values too low to detect

Proteomics and metabolomics often miss low values. `missing` is the share. It
matters most for proteins that go down, here by a third:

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

The built-in test fills the gaps with half of the lowest value measured, a common choice. A
[pilot](pilots.md) learns `missing` from empty (NaN) cells.

When looking for [links](links.md), also add `effect_scale="underlying"`: the effect is that before values go missing.

!!! note "Missing by chance is different"
    For lost samples or failed runs, use `dropout` in the plan.

## Microbes that some people don't have

`absent` is the share of people without the microbe, however deep you sequence. `mean` and `log_sd` then describe
those who carry it.

```python
gut = op.Microbiome(mean=1000, log_sd=1.5, absent=0.4, features=100)
```

Leave it out with a pilot, which includes this already.

## Reads are shares of a total

In a microbiome table, reads add up to a fixed total. If one microbe blooms, all others seem to shrink. Set
`compositional=True` if your table holds **all** microbes:

```python
import numpy as np

# A made-up pilot; use your own table of raw counts
rng = np.random.default_rng(1)
abundance = rng.lognormal(mean=rng.normal(5, 1.5, 40), sigma=1.4, size=(20, 40))
taxa = rng.poisson(abundance)

for compositional in (False, True):
    layer = op.Microbiome.from_pilot(taxa, compositional=compositional)
    study = op.plan_comparison(layer, fold_change=10, changed_fraction=0.1)
    print(compositional, f"{study.estimate_power(n=30, simulations=200).fdr:.0%} of findings are false")
```

```text
False 5% of findings are false
True 36% of findings are false
```

A finding counts as false here if the microbe's true amount did not change, even though its share of the reads did. Such
findings can become very common, and **more people make it worse, not better**. In real gut data, with the
most common microbe growing tenfold, over 90% of findings were false. You can try a remedy by passing
[your own test](tests.md#your-own-test).

This works when comparing groups, not for links.
