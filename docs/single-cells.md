# Single-cell RNA-seq

For differences in gene expression between groups within one cell type, such as the B cells of patients and controls.

```python
import omnipower as op

blood = op.SingleCell(mean=0.5, dispersion=0.1, cells=100, features=1000)
study = op.plan_comparison(blood, fold_change=1.5)
print(study.estimate_power(n=20, simulations=200))
```

```text
n = 20 cases and 20 controls
  effect: fold change = 1.5
  power: 56.9% (95% CI 55.7% to 58.2%), 50 changed feature(s)
  false discovery rate: 4.4%
  1000 test(s), correction: bh, alpha 0.05; t-test
  method: simulation, 200 simulated studies
  note: n is the number of donors, each with 100 cells of this type
  note: all features have identical variation, which underestimates the sample size: in six real datasets, 1.1 to 2 times as many participants were needed. See from_pilot
```

!!! warning "`n` is the number of donors, not cells"
    Cells of one donor are not independent. In real blood cells without any true difference, treating cells as independent samples
    made 14-41% of genes appear significant. omnipower sums the cells of each donor (pseudobulk) and compares donors.

| Parameter | Definition |
|---|---|
| `mean` | Average count of a gene **per cell** |
| `dispersion` | Variation between donors |
| `cells` | Cells of this type per donor |
| `cell_dispersion` | Variation between the cells of one donor. The default, 0.5, was typical for genes in blood |

## Number of donors and cells

```python
for cells in (20, 100, 500):
    layer = op.SingleCell(mean=0.5, dispersion=0.1, cells=cells, features=1000)
    study = op.plan_comparison(layer, fold_change=1.5)
    powers = [study.estimate_power(n=n, simulations=100).power
              for n in (10, 20, 40)]
    print(cells, "cells:", *(f"{power:.0%}" for power in powers))
```

```text
20 cells: 1% 13% 69%
100 cells: 6% 57% 97%
500 cells: 8% 70% 99%
```

The columns are 10, 20 and 40 donors per group. Additional cells increase the power only up to a point. Beyond it, only
additional donors do.

## Unequal cell numbers

Specify a list of cell numbers from a similar study, not the average:

```python
uneven = op.SingleCell(mean=0.5, dispersion=0.1, cells=[30, 85, 140],
                       features=1000)
```

Donors with few cells reduce the power more than donors with many increase it. For B cells of real donors, the average predicted
88% power, the list 75%, and 70% was observed.

## Pilot data

See [Pilot data](pilots.md#single-cell-data).

No extra zeros need to be modelled: once cells are summed, low counts explain them.
