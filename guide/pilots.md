# Use a pilot

A pilot table tells omnipower how much each feature varies, and which features move together. Put samples in rows and
features in columns.

```python
import numpy as np
import pandas as pd
import omnipower as op

# A made-up pilot of 20 people and 50 metabolites, so that this page runs.
# Use your own instead: table = pd.read_csv("pilot.csv", index_col=0)
rng = np.random.default_rng(1)
table = pd.DataFrame(rng.lognormal(sigma=rng.uniform(0.3, 0.9, 50), size=(20, 50)))
group = ["patient"] * 10 + ["control"] * 10

metabolites = op.Metabolomics.from_pilot(table, groups=group)
study = op.plan_comparison(metabolites, fold_change=2, changed_fraction=0.1)
print(study.estimate_power(n=20, simulations=200))
```

```text
n = 20 cases and 20 controls
  effect: fold change = 2
  power: 72.5% (95% CI 69.3% to 75.7%), 5 changed feature(s)
  doubt from the pilot: power could be 65% to 77%
  false discovery rate: 5.3%
  50 test(s), correction: bh, alpha 0.05; limma's moderated t-test
  method: simulation, 200 simulated studies
```

Every kind of [data](data.md) has `from_pilot`. `groups` has one label per sample, in the same order as the table. Differences between the
groups are removed first, so that they don't count as variation.

!!! warning "A pilot never supplies the effect"
    Small pilots exaggerate effects, so omnipower doesn't read them off for you. You still
    [choose the effect](effects.md).

## What each layer needs

| Layer | Values in the table | Also |
|---|---|---|
| `RNASeq`, `Microbiome`, `Counts` | **Raw** counts, not normalised | `depth=` if the table holds only some features: total reads per sample |
| `Metabolomics`, `Proteomics`, `LogNormal` | Levels above zero, not logs | Leave values too low to detect empty (NaN), not zero |
| `Normal` | Any numbers | |
| `Binary` | 0 and 1 | |
| `Genotype` | 0, 1 and 2 | |

When comparing groups, also say which group is the `control` if you have counts, yes/no data or empty cells: its average,
or its share of values too low to detect, is the starting level.

```python
counts = pd.DataFrame(rng.negative_binomial(3, 0.03, (20, 50)))
genes = op.RNASeq.from_pilot(counts, groups=group, control="control")
```

## People measured twice

Say who each sample is from, and `within_person` is learned too:

```python
visit = ["before", "after"] * 10
person = np.repeat(np.arange(10), 2)

layer = op.Metabolomics.from_pilot(table, groups=visit, person=person)
study = op.plan_comparison(layer, fold_change=2, changed_fraction=0.1, paired=True)
print(f"{study.estimate_power(n=20, simulations=200).power:.0%}")
```

```text
67%
```

## Single cells

Use a table of cells x genes for one cell type, and say which donor each cell is from. A scipy sparse matrix is fine.

```python
cell_table = rng.poisson(1, (500, 30))
donor = np.repeat(np.arange(10), 50)

layer = op.SingleCell.from_pilot(cell_table, donor=donor, cells=200)
```

`cells=200` plans for 200 cells per donor, whatever the pilot had. Drop rare genes first.

## Links between two layers

```python
proteins = op.Proteomics.from_pilot(pd.DataFrame(rng.lognormal(size=(20, 30))))
study = op.plan_correlation(proteins, metabolites, rho=0.5, partner_fraction=0.1)
print(f"{study.estimate_power(n=80, simulations=200).power:.0%}")
```

```text
80%
```

Features of a pilot move together, so a real link brings weaker ones along. If IL6 goes with a metabolite and TNF follows
IL6, then TNF goes with it a little too. Finding that is not a false discovery, and missing it does not lower your power.
Count direct partners only in `partners`.

There is one exception. If a cytokine has several partners, metabolites similar to those partners don't come along by
themselves, so count the ones you expect.

## How sure is a small pilot?

Not very. The 20 people you happened to measure may all be more alike than most people, or less, and then the whole plan is
off. A plan for groups or pairs shows how far:

```python
study = op.plan_comparison(metabolites, fold_change=2, changed_fraction=0.1)
result = study.estimate_sample_size(simulations=200)
print(result.n, result.n_range)
print(f"{result.power_range[0]:.0%} to {result.power_range[1]:.0%}")
```

```text
26 (21, 28)
76% to 86%
```

- `n_range` is the n you would need if people really vary less, or more, than in your pilot.
- `power_range` is the power at the planned n in those two cases.

Here is why it matters. We drew 40 pilots of 20 people from one real cohort, where 25 per group were really needed. The plans
went from 15 to 46:

![Ranges of n from 40 pilots of 20 people. 31 hold the 25 that were really needed; the other 9 end just below it.](img/pilot-range.svg)

**What to do with it**

- Recruit towards the upper end if you can.
- If that is too many, measure more pilot people first. In that cohort the typical range shrank like this:

| People in the pilot | Typical plan | Typical range |
|---:|---:|---:|
| 10 | 21 | 12 to 44 |
| 20 | 22 | 13 to 38 |
| 40 | 22 | 16 to 31 |

**What it can't do**

- It is not a guarantee: the true power was inside in [about six of seven checks](accuracy.md#is-the-range-for-a-small-pilot-right).
- It says nothing about the effect you chose.
- There is none for links, whose test only uses ranks, nor for yes/no data. With `cohens_d` the effect is already
  in SDs, so it isn't needed, except for pathways and for pilots of pairs. `result.unavailable` gives the reason.

## Can a public study be the pilot?

Only if you have nothing better. Labs differ in how much their samples vary, and nothing in a public study tells you how yours
compares. We planned 11 real studies twice: from a public study of the same tissue and condition by another lab, with 18 to
108 people, and from 10 people of the cohort itself.

| Pilot | n typically off by a factor of | Range held the n really needed |
|---|---:|---:|
| 10 of your own people | 1.15 | 93% |
| A public study | 1.6 | 5 of 11 |

In the worst case, the liver, the public study asked for 40 people per group where 9 were enough. The
[full table](accuracy.md#public-studies-as-pilots) has all 11.

- **Measure a few of your own people first**, with the same protocol as the real study. Ten told us more than a large public study.
- **If you have no table at all**, omnipower [comes with some studies](data.md#from-a-public-study-if-you-have-no-data-yet).
- **If a public study is all you have**, the range is too narrow: it knows how many people were in that study, not how your
  lab differs. Plan from several studies if you can, and see how far apart they are.
- **Don't add one to your own pilot** to make it look larger. We tried a few ways of mixing
  them, and none helped reliably.
