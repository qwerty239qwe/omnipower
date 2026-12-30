# Pilot data

`from_pilot` estimates the variation of each feature, and the correlations between features, from a table with samples in rows
and features in columns.

```python
import numpy as np
import pandas as pd
import omnipower as op

# Simulated example data: 20 participants, 50 metabolites
# With real data: table = pd.read_csv("pilot.csv", index_col=0)
rng = np.random.default_rng(1)
sigma = rng.uniform(0.3, 0.9, 50)
table = pd.DataFrame(rng.lognormal(sigma=sigma, size=(20, 50)))
group = ["patient"] * 10 + ["control"] * 10

metabolites = op.Metabolomics.from_pilot(table, groups=group)
study = op.plan_comparison(metabolites, fold_change=2, changed_fraction=0.1)
print(study.estimate_power(n=20, simulations=200))
```

```text
n = 20 cases and 20 controls
  effect: fold change = 2
  power: 72.5% (95% CI 69.3% to 75.7%), 5 changed feature(s)
  pilot uncertainty: power 65% to 77%
  false discovery rate: 5.3%
  50 test(s), correction: bh, alpha 0.05; limma's moderated t-test
  method: simulation, 200 simulated studies
```

All [data layers](data.md) except `PolygenicScore` have `from_pilot`. `groups` contains one label per sample, in the order of the
table. Differences between the groups are removed first, so that they don't count as variation.

!!! warning "Effect sizes are not taken from the pilot"
    Small pilots exaggerate effects, so omnipower does not estimate them. The [effect size](effects.md) must still be chosen.

## Requirements by layer

| Layer | Values in the table | Notes |
|---|---|---|
| `RNASeq`, `Microbiome`, `Counts` | **Raw** counts, not normalised | `depth=` if the table contains only some of the features: total reads per sample |
| `Metabolomics`, `Proteomics`, `LogNormal` | Positive levels, not logs | Leave values below the detection limit empty (NaN), not zero |
| `Normal` | Any numbers | |
| `Binary` | 0 and 1 | |
| `Genotype` | 0, 1 and 2 | |

For group comparisons of counts, binary data or tables with empty cells, also specify the `control` group. Its average, or its
proportion of values below the detection limit, is the baseline.

```python
counts = pd.DataFrame(rng.negative_binomial(3, 0.03, (20, 50)))
genes = op.RNASeq.from_pilot(counts, groups=group, control="control")
```

## Repeated measurements

If the participant of each sample is specified, `within_person` is estimated as well:

```python
visit = ["before", "after"] * 10
person = np.repeat(np.arange(10), 2)

layer = op.Metabolomics.from_pilot(table, groups=visit, person=person)
study = op.plan_comparison(layer, fold_change=2, changed_fraction=0.1,
                           paired=True)
print(f"{study.estimate_power(n=20, simulations=200).power:.0%}")
```

```text
67%
```

## Single-cell data

Supply a table of cells x genes for one cell type, and the donor of each cell. A scipy sparse matrix is accepted.

```python
cell_table = rng.poisson(1, (500, 30))
donor = np.repeat(np.arange(10), 50)

layer = op.SingleCell.from_pilot(cell_table, donor=donor, cells=200)
```

`cells=200` plans for 200 cells per donor, regardless of the number in the pilot. Remove rare genes first.

## Correlations between two layers

```python
proteins = op.Proteomics.from_pilot(pd.DataFrame(rng.lognormal(size=(20, 30))))
study = op.plan_correlation(proteins, metabolites, rho=0.5,
                            partner_fraction=0.1)
print(f"{study.estimate_power(n=80, simulations=200).power:.0%}")
```

```text
80%
```

Features of a pilot are correlated, so a real link induces weaker ones. If IL6 is linked to a metabolite and TNF correlates with
IL6, then TNF is weakly linked to the metabolite too. Detecting such a link is not a false discovery, and missing it does not
reduce the power. Count direct partners only in `partners`.

There is one exception. If a cytokine has several partners, metabolites that correlate with those partners are not linked
automatically, so include the expected ones in `partners`.

## Uncertainty from small pilots

A small pilot may by chance include participants who are more, or less, alike than the population, which affects the whole plan.
Plans for groups or pairs report the possible extent:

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

- `n_range` is the n needed if the true variation is lower, or higher, than in the pilot.
- `power_range` is the power at the planned n in those two cases.

As an example, 40 pilots of 20 participants were drawn from one real cohort, in which 25 per group were needed. The plans ranged
from 15 to 46:

![Ranges of n from 40 pilots of 20 participants. 31 contain the true n of 25; the other 9 end just below it.](img/pilot-range.svg)

**Recommendations**

- Recruit towards the upper end of the range if possible.
- Otherwise, extend the pilot first. In the same cohort the typical range narrowed as follows:

| Participants in the pilot | Typical plan | Typical range |
|---:|---:|---:|
| 10 | 21 | 12 to 44 |
| 20 | 22 | 13 to 38 |
| 40 | 22 | 16 to 31 |

**Limitations**

- The range is not a guarantee: it contained the true power in [about six of seven checks](accuracy.md#coverage-of-the-pilot-range).
- It does not cover uncertainty in the effect size.
- It is not available for correlations, whose test uses only ranks, or for binary data. With `cohens_d` the effect is already
  in SDs, so no range is needed, except for pathways and for pilots of pairs. `result.unavailable` gives the reason.

## Public data as a pilot

Public data should be used only if no better source is available. Variation differs between labs, and a public study does not show
how yours compares. 11 real studies were planned twice: from a public study of the same tissue and condition by another lab, with
18 to 108 participants, and from 10 participants of the cohort itself.

| Pilot | Typical error of n, as a factor | Range contained the n needed |
|---|---:|---:|
| 10 participants of the same cohort | 1.15 | 93% |
| A public study | 1.6 | 5 of 11 |

In the worst case, the liver, the public study gave 40 participants per group where 9 were enough. The
[full table](accuracy.md#public-data-as-pilots) lists all 11.

- **Measure a few of your own participants first**, with the protocol of the planned study. Ten were more informative than a large
  public study.
- **If no table is available**, use the [reference datasets](data.md#public-reference-datasets) included in omnipower.
- **If a public study is the only source**, the range is too narrow: it reflects the size of that study, not the difference between
  labs. Plan from several studies if possible, and compare the results.
- **Do not combine public data with your own pilot** to increase its size. Several ways of combining them were tested, and none
  helped reliably.
