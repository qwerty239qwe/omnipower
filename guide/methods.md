# Simulation and formula

Two methods are available, selected with `method`.

| | `"simulation"` (default) | `"formula"` |
|---|---|---|
| Principle | Simulates many studies and counts the detected effects | Calculates the power directly |
| Speed | Seconds; up to a few minutes for thousands of features | Usually instant |
| Supports | All plans | Simple plans, listed below |
| Recommended for | Many features, pilot data, custom tests | One feature, quick estimates |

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

The small difference is simulation error. The formula never switches to simulation automatically: if a plan is not supported, an
error explains why.

## Plans supported by the formula

The formula requires the built-in test, and either a single test or `"bonferroni"` or `None` as correction.

| Study | Supported data |
|---|---|
| Correlation | Continuous layers and `Genotype`. With pilot data, `cutoffs` are not supported |
| Two groups | Continuous layers and `RNASeq`, `Counts`, `SingleCell` with nearly equal variation and no pilot data. `Binary` up to 600 per group |
| Paired, also with a control arm | Continuous layers with nearly equal variation and no pilot data |

`missing` values and `Microbiome` are not supported. Counts also require averages of at least 3, a dispersion up to 1.5 and 5
participants per group.

For correlations, the formula overestimates the power by up to 10 percentage points if n is below about 20, the correlation is 0.8 or
more, and the correction is strict. Use simulation in this case.

## Reproducibility

Simulations use a fixed `seed`, so repeated runs give the same result. Use another value, such as `seed=1`, to assess the simulation
error. `estimate_sample_size` verifies its result once with new random numbers and adds a note if the power falls below the
target.
