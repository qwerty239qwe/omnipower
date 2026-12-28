# Read the result

Print a result to see everything that matters:

```python
import omnipower as op

proteins = op.Proteomics(cv=0.5, features=100)
study = op.plan_comparison(proteins, fold_change=1.5, changed_fraction=0.1, dropout=0.1)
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
  note: every feature was given the same variation, so this is a rough idea. Real ones differ: six data sets needed 1.1 to 2 times as many people. See from_pilot
```

## Line by line

| Line | Meaning |
|---|---|
| **n** | People with usable data, per group, or pairs. "Recruit" adds those you expect to lose through `dropout`. Controls you already have don't need recruiting |
| **effect** | The effect you planned for |
| **power** | The share of the real effects that a study finds, on average |
| **95% CI** | How exact the simulation is. More simulations make it narrower |
| **doubt from the pilot** | Only with a pilot: what the power, and the n needed, could be [given how small it is](pilots.md#how-sure-is-a-small-pilot) |
| **false discovery rate** | The share of findings that are false, on average |
| **note** | Something to think about. Read these |

!!! note "What the intervals do not cover"
    Neither says whether the *effect* you chose is right. If the true one is smaller, the real power is lower, however narrow
    the intervals.

## Use the numbers in code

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

| Field | Meaning |
|---|---|
| `power` | As above, from 0 to 1 |
| `power_range`, `n_range` | With a pilot: the lowest and highest that it leaves open |
| `fdr` | Share of findings that are false |
| `fwer` | Chance of any false finding |
| `at().p_any_target` | Chance of finding at least one real effect |
| `notes` | The notes, as text |
| `unavailable` | Why a field is `None` |

## Write it up

`summarize()` puts a result into full sentences, for a grant application or a methods section:

```python
csf = op.Proteomics.from_reference("Bader2020")
plan = op.plan_comparison(csf, fold_change=1.5, changed_fraction=0.1, dropout=0.1)
answer = plan.estimate_sample_size(simulations=200)
print(answer.summarize())
```

```text
We need 33 cases and 33 controls with usable data. Allowing for 10% dropout,
we will recruit 37 of each (74 in total). Such a study is expected to find 80%
(average power) of the proteins that differ 1.5-fold, using limma's moderated
t-test at a false discovery rate of 5% (Benjamini-Hochberg, 856 proteins
tested). The numbers for the proteins come from Bader2020, a public study of
spinal fluid from 197 people (Alzheimer's patients and controls). Estimated
from 200 simulated studies with omnipower 0.1.0 (seed 0).

Assumption                         Value                         Source
Proteins tested                    856                           Bader2020
Variation (cv)                     typically 0.37 (0.14 to 13)   Bader2020
Share of values missing (missing)  typically 0.0092 (0 to 0.23)  Bader2020
Proteins that differ               86 (10%)                      chosen
Size of the difference             1.5-fold                      chosen
False discovery rate               5%                            default
Dropout                            10%                           chosen

Data of Bader2020: https://doi.org/10.15252/msb.20199356 (Apache 2.0)

Note: the variation comes from Bader2020, another lab's study. Two labs'
studies of one tissue gave plans 1.6 times apart: compare several, and measure
some of your own people.

Note: 80% is within simulation error; more simulations would sharpen n.
```

The table lists every assumption, and its last column says where the number comes from:

| Source | Meaning | What to do |
|---|---|---|
| A study's name | Measured in that public study | Cite it: the link is below the table |
| `pilot` | Measured in the table you gave to `from_pilot` | Say whose data it is |
| `chosen` | You decided it | Give your reason. omnipower can't know it |
| `given` | You typed one number for each feature | Say where they are from |
| `default` | You left it as it was | Check that it suits you |
| `calculated` | It follows from the others | |

The notes at the end are for you, not for your readers.

It works for every kind of plan, and for every size of a curve: `curve.results[2].summarize()`.

## Keep a record

`to_dict` holds everything needed to report a plan or check it later: the design, the random seed, the package version, all
sizes and error rates, the notes, and how the search went.

```python
import json

record = result.to_dict()
print(record["seed"], record["power"][0]["standard_error"])
text = json.dumps(record, indent=2)      # save this next to your application
```

```text
0 0.014181123769179363
```

`to_dict(replicates=True)` adds the scores of every simulated study. Of a pilot, a record holds the averages and spread of
each feature, and no person's values.

## Power curves

Draw a curve with `plot()`. It needs matplotlib:

```python
curve = study.estimate_power_curve(n=[10, 20, 30, 40, 50], simulations=200)
curve.plot()
```

Draw several curves one after the other to compare them, such as three effects. In a script, `plt.figure()` starts a new
chart. Jupyter does that in every cell.

```python
import matplotlib.pyplot as plt

plt.figure()
for fold in (1.3, 1.5, 2):
    plan = op.plan_comparison(proteins, fold_change=fold, changed_fraction=0.1)
    several = plan.estimate_power_curve(n=range(10, 101, 10), simulations=200)
    several.plot(label=f"{fold}-fold")
```

![Power against people per group for three effects. For 80% power, a 2-fold change needs 16 people per group, 1.5-fold 40 and 1.3-fold about 90.](img/power-curves.svg)

| You want | Write |
|---|---|
| A file | `ax = curve.plot()`, then `ax.figure.savefig("power.png", dpi=300)` |
| A title, other labels or limits | `ax.set_title("Pilot")`, `ax.set_xlabel("Patients per arm")`, `ax.set_xlim(0, 60)` |
| A name in the legend | `curve.plot(label="blood")` |
| The dashed line at 90%, or none | `curve.plot(power=0.9)`, `curve.plot(power=None)` |
| Another look | `curve.plot(color="black", marker="s", linestyle=":", linewidth=2)`, or anything else that matplotlib's `errorbar` takes |
| A panel of your own figure | `curve.plot(ax=axes[0])` |
| The size you need as a line | `ax.axvline(study.estimate_sample_size().n)` |

The small bars are the luck of the simulation, and shrink with more `simulations`. A plan from a pilot also gets a shaded
band: what the pilot's few people [leave open](pilots.md).

For your own analysis, turn the curve into a table with `rows()`:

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

`first_crossing` is the smallest of your sizes that reaches the power.

## Is 80% power enough?

80% is a convention, not a law. It means that one in five real effects is missed on average. Use 90% if missing one is
costly or people can't be measured again.
