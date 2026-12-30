# Interpreting results

Printing a result shows its main values:

```python
import omnipower as op

proteins = op.Proteomics(cv=0.5, features=100)
study = op.plan_comparison(proteins, fold_change=1.5, changed_fraction=0.1,
                           dropout=0.1)
result = study.estimate_power(n=30, simulations=200)
print(result)
```

```text
n = 30 cases and 30 controls (recruit 34 cases and 34 controls)
  effect: fold change = 1.5
  power: 57.0% (95% CI 54.2% to 59.7%), 10 changed feature(s)
  false discovery rate: 4.2%
  100 test(s), correction: bh, alpha 0.05; t-test
  method: simulation, 200 simulated studies
  note: all features have identical variation, which underestimates the sample size: in six real datasets, 1.1 to 2 times as many participants were needed. See from_pilot
```

## Output

| Line | Definition |
|---|---|
| **n** | Participants with usable data per group, or pairs. "Recruit" adds the expected losses from `dropout`. Controls that are already available are not included in recruitment |
| **effect** | The planned effect size |
| **power** | Average proportion of the real effects that are detected |
| **95% CI** | Precision of the simulation. More simulations give a narrower interval |
| **pilot uncertainty** | With pilot data only: range of the power, and of the n needed, given [the size of the pilot](pilots.md#uncertainty-from-small-pilots) |
| **false discovery rate** | Average proportion of findings that are false |
| **note** | Assumptions and warnings that need attention |

!!! note "Uncertainty in the effect size is not included"
    Neither interval covers the choice of the *effect size*. If the true effect is smaller, the real power is lower, however
    narrow the intervals.

## Access in code

```python
print(result.n, result.n_controls, result.n_total)
print(result.n_recruited)
print(result.power)
```

```text
30 30 60
{'cases': 34, 'controls': 34}
0.5695
```

| Field | Definition |
|---|---|
| `power` | Power, from 0 to 1 |
| `power_range`, `n_range` | With pilot data: lowest and highest values given the size of the pilot |
| `fdr` | Proportion of findings that are false |
| `fwer` | Probability of any false finding |
| `at().p_any_target` | Probability of detecting at least one real effect |
| `notes` | The notes, as text |
| `unavailable` | Reason why a field is `None` |

## Written summary

`summarize()` describes a result in full sentences, for a grant application or a methods section:

```python
csf = op.Proteomics.from_reference("Bader2020")
plan = op.plan_comparison(csf, fold_change=1.5, changed_fraction=0.1,
                          dropout=0.1)
answer = plan.estimate_sample_size(simulations=200)
print(answer.summarize())
```

```text
The study requires 33 cases and 33 controls with usable data. Allowing for 10%
dropout, we will recruit 37 of each (74 in total). Such a study is expected to
detect 80% (average power) of the proteins that differ 1.5-fold, using limma's
moderated t-test at a false discovery rate of 5% (Benjamini-Hochberg, 856
proteins tested). The parameters of the proteins are taken from Bader2020, a
public study of spinal fluid from 197 participants (Alzheimer's patients and
controls). Estimated from 200 simulated studies with omnipower 0.1.0 (seed 0).

Assumption                              Value                      Source
Proteins tested                         856                        Bader2020
Variation (cv)                          median 0.37 (0.14 to 13)   Bader2020
Proportion of missing values (missing)  median 0.0092 (0 to 0.23)  Bader2020
Proteins that differ                    86 (10%)                   chosen
Size of the difference                  1.5-fold                   chosen
False discovery rate                    5%                         default
Dropout                                 10%                        chosen

Data of Bader2020: https://doi.org/10.15252/msb.20199356 (Apache 2.0)

Note: the variation is taken from Bader2020, a study by another lab. Plans
from two labs' studies of the same tissue typically differed 1.6-fold: compare
several studies, and measure participants of your own if possible.

Note: 80% is within simulation error; more simulations would give a more
precise n.
```

The table lists every assumption with its source:

| Source | Definition | In the application |
|---|---|---|
| Name of a study | Measured in that public study | Cite the study, linked below the table |
| `pilot` | Measured in the table given to `from_pilot` | State the origin of the data |
| `chosen` | Set by you | Justify the choice |
| `given` | Individual values that you entered for each feature | State their origin |
| `default` | Default setting | Confirm that it suits the study |
| `calculated` | Derived from the other values | |

The notes at the end are intended for the investigator, not for the application.

`summarize()` is available for all plans, and for each sample size of a power curve: `curve.results[2].summarize()`.

## Records

`to_dict` returns everything needed to report or verify a plan: the design, random seed, package version, all sample sizes and
error rates, the notes, and the steps of the search.

```python
import json

record = result.to_dict()
print(record["seed"], record["power"][0]["standard_error"])
text = json.dumps(record, indent=2)      # store with the application
```

```text
0 0.014181123769179363
```

`to_dict(replicates=True)` adds the results of every simulated study. For pilot data, a record contains the average and spread of
each feature, but no individual values.

## Power curves

`plot()` draws a power curve with matplotlib:

```python
curve = study.estimate_power_curve(n=[10, 20, 30, 40, 50], simulations=200)
curve.plot()
```

Consecutive calls draw into the same chart, for example to compare effect sizes. In a script, `plt.figure()` starts a new
chart. In Jupyter, every cell does.

```python
import matplotlib.pyplot as plt

plt.figure()
for fold in (1.3, 1.5, 2):
    plan = op.plan_comparison(proteins, fold_change=fold, changed_fraction=0.1)
    several = plan.estimate_power_curve(n=range(10, 101, 10), simulations=200)
    several.plot(label=f"{fold}-fold")
```

![Power against participants per group for three effects. For 80% power, a 2-fold change requires 16 participants per group, 1.5-fold 40 and 1.3-fold about 90.](img/power-curves.svg)

| Option | Code |
|---|---|
| Save to a file | `ax = curve.plot()`, then `ax.figure.savefig("power.png", dpi=300)` |
| Title, axis labels and limits | `ax.set_title("Pilot")`, `ax.set_xlabel("Patients per arm")`, `ax.set_xlim(0, 60)` |
| Legend label | `curve.plot(label="blood")` |
| Reference line at 90%, or none | `curve.plot(power=0.9)`, `curve.plot(power=None)` |
| Line style | `curve.plot(color="black", marker="s", linestyle=":", linewidth=2)`, or any other argument of matplotlib's `errorbar` |
| Panel of an existing figure | `curve.plot(ax=axes[0])` |
| Vertical line at the required sample size | `ax.axvline(study.estimate_sample_size().n)` |

Error bars show the simulation error, which decreases with more `simulations`. Plans from pilot data also have a shaded band for
the [uncertainty from the pilot](pilots.md#uncertainty-from-small-pilots).

`rows()` converts the curve to a table:

```python
import pandas as pd

table = pd.DataFrame(curve.rows())
print(table[["n", "power", "fdr"]].round(2).to_string(index=False))
print(curve.first_crossing(power=0.8))
```

```text
 n  power  fdr
10   0.06 0.06
20   0.30 0.05
30   0.57 0.04
40   0.80 0.04
50   0.92 0.04
40
```

`first_crossing` returns the smallest of the given sample sizes that reaches the power.

## Choice of power

80% is a convention: on average, one in five real effects is missed. Use 90% if a missed effect is costly or measurements can't
be repeated.
