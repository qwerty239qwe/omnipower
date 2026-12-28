# Single cells

For questions like "which genes differ in the B cells of patients?" Study one cell type at a time.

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
  note: n counts donors, each with 100 cells of this type
  note: every feature was given the same variation, so this is a rough idea. Real ones differ: six data sets needed 1.1 to 2 times as many people. See from_pilot
```

!!! warning "`n` counts donors, not cells"
    A thousand cells of one person are still one person. Treating cells as people made 14-41% of genes look significant in
    real blood cells where nothing differed. omnipower adds up the cells of each donor and compares donors.

| Number | Meaning |
|---|---|
| `mean` | Average count of a gene **per cell** |
| `dispersion` | How much donors differ |
| `cells` | Cells of this type per donor |
| `cell_dispersion` | How much the cells of one donor differ. The default, 0.5, was typical for genes in blood |

## More donors or more cells?

```python
for cells in (20, 100, 500):
    layer = op.SingleCell(mean=0.5, dispersion=0.1, cells=cells, features=1000)
    study = op.plan_comparison(layer, fold_change=1.5)
    powers = [study.estimate_power(n=n, simulations=100).power for n in (10, 20, 40)]
    print(cells, "cells:", *(f"{power:.0%}" for power in powers))
```

```text
20 cells: 1% 13% 69%
100 cells: 6% 57% 97%
500 cells: 8% 70% 99%
```

The columns are 10, 20 and 40 donors per group. More cells help only up to a point. After that, only more donors do.

## Donors differ in their number of cells

Give a list from a similar study, not the average:

```python
uneven = op.SingleCell(mean=0.5, dispersion=0.1, cells=[30, 85, 140], features=1000)
```

Donors with few cells cost more than donors with many bring. For B cells of real donors, the average promised 88% power,
the list 75%, and 70% was found.

## From a pilot

See [Use a pilot](pilots.md#single-cells).

You don't need to add extra zeros. Once cells are added up, low counts explain them.
