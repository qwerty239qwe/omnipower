# Simulation or formula

There are two ways to get an answer. You choose with `method`.

| | `"simulation"` (default) | `"formula"` |
|---|---|---|
| How | Makes up many studies and counts what they find | Calculates it |
| Speed | Seconds; up to a few minutes for thousands of features | Usually instant |
| Works for | Everything | Simple plans, below |
| Use it for | Many features, pilots, your own test | One feature, quick answers |

```python
import omnipower as op

study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
for method in ("formula", "simulation"):
    print(method, f"{study.estimate_power(n=31, method=method).power:.1%}")
```

```text
formula 80.9%
simulation 82.8%
```

The small gap is chance. The formula never switches to simulation by itself: if it can't answer, it says why.

## What the formula covers

It needs the built-in test, and either a single test or `"bonferroni"` or `None` as correction.

| Study | Formula for |
|---|---|
| Links | Continuous layers and `Genotype`. With a pilot, not with `cutoffs` |
| Two groups | Continuous layers and `RNASeq`, `Counts`, `SingleCell` with nearly equal spreads and no pilot. `Binary` up to 600 per group |
| Before and after, also with a control arm | Continuous layers with nearly equal spreads and no pilot |

There is none for `missing` values or `Microbiome`. For counts it also needs averages of at least 3, a dispersion up to 1.5
and 5 people per group.

For links, the formula is up to 10 points too hopeful when n is below about 20, the correlation is 0.8 or more, and the correction
is strict. Use simulation there.

## Same answer every time

Simulations start from a fixed `seed`, so running a plan again gives the same answer. Pass another, such as `seed=1`, to see how much
chance matters. `estimate_sample_size` checks its answer once on fresh random numbers and adds a note if that
falls short.
