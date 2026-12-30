# Pathway analysis

A pathway analysis tests whether a set of genes changes together. It can require fewer participants than testing genes
individually, because many small changes in the same direction add up.

It requires pilot data and gene sets:

```python
import numpy as np
import pandas as pd
import omnipower as op

# Simulated example data: raw counts, participants x genes
rng = np.random.default_rng(1)
genes = [f"GENE{i}" for i in range(600)]
together = rng.normal(size=(30, 30)).repeat(20, axis=1)
mean = 100 * np.exp(0.15 * together + 0.4 * rng.normal(size=(30, 600)))
counts = pd.DataFrame(rng.poisson(mean), columns=genes)
pathways = {f"Pathway {k}": genes[20 * k:20 * k + 20] for k in range(30)}

study = op.plan_comparison(op.RNASeq.from_pilot(counts), gene_sets=pathways,
                           changed_sets=["Pathway 3"], changed_in_set=0.5,
                           fold_change=1.4)
print(study.estimate_power(n=30, simulations=200))
```

```text
n = 30 cases and 30 controls
  effect: fold change = 1.4
  power: 52.5% (95% CI 45.6% to 59.3%), 1 changed gene set(s)
  pilot uncertainty: power 19% to 96%
  false discovery rate: 5.5%
  30 test(s), correction: bh, alpha 0.05; limma's moderated t-test on gene set scores
  method: simulation, 200 simulated studies
  note: assumes that 50% of the genes in a changed set change, all in the same direction
```

- **`gene_sets`** is a dict of names and genes. The gene IDs must match those of the table.
- **`changed_sets`** are the pathways expected to change. If omitted, a proportion of `changed_fraction` (default 5%) is drawn at
  random.
- **`changed_in_set`** is the proportion of their genes that change, by `fold_change`. It is an assumption, so compare several
  values.

`estimate_sample_size` and `estimate_detectable_effect` are also available, as are paired designs, single cells, proteins and
metabolites.

## Gene sets from a file

MSigDB, Reactome and Enrichr provide GMT files:

```python
def read_gmt(path):
    with open(path, encoding="utf-8") as file:
        rows = [line.rstrip("\n").split("\t") for line in file]
    return {name: members for name, _, *members in rows}
```

Exclude very small and very large sets, for example below 15 and above 200 genes. Fewer tests also reduce the multiple testing
correction.

## Analysis of the collected data

The plan assumes one score per participant and pathway, compared between groups. GSVA and ssGSEA follow the same principle. The
score used here is the average z-score of the genes:

```python
# 1. Normalise the depth and take logs
depth = counts.sum(axis=1)
logs = np.log(counts.div(depth / depth.mean(), axis=0) + 0.5)

# 2. Convert to z-scores over both groups
z = (logs - logs.mean()) / logs.std()

# 3. Average per pathway: participants x pathways
scores = pd.DataFrame({name: z[members].mean(axis=1)
                       for name, members in pathways.items()})
```

1. Normalise all samples to the same depth and take logs. For metabolites and proteins take logs only. `Normal` values remain
   unchanged.
2. Convert each gene to z-scores **over both groups together**, and all visits. Z-scores within each group would remove the
   difference of interest. A gene that never varies counts as 0.
3. Average over the measured genes of each pathway. For pairs, do this per visit and then take the difference.
4. Compare the scores between groups with the test named in the plan (limma's moderated t-test), and correct for all pathways
   tested.

!!! warning "Many pathway tests give false positives"
    Genes of a pathway are correlated, even without a difference between groups. Tests that treat genes as independent mistake
    this for a finding. Patients of the same kind were split at random, so that every pathway found was a false positive:

    | Test | Studies that reported a pathway |
    |---|---:|
    | One score per participant (this plan) | **1%** |
    | Over-representation in a list of genes | 73% |
    | Ranking of all genes, assumed independent | 100% |

    The last two are simplified implementations, not published tools. If your tool permutes genes, or takes only a gene list,
    test it in the same way on your own controls.

To plan with another tool, supply it as a [custom test](tests.md#custom-tests). It receives all genes and returns a p-value for
each gene set.

## Pilot data requirement

The power depends on the correlations between genes, which only data can provide. Without them genes would be independent and the
power far too high, so omnipower requires a pilot. Use your own participants if possible, however few: ten of them were
better than [a larger public study](pilots.md#public-data-as-a-pilot).

Consider the reported range, not only the estimate. A few shared patterns drive most pathways, so errors in a pilot affect all
of them together. See the validation with [real pilots of 20 and 50 participants](accuracy.md#pathway-analysis).

## Limitations

- **Mixed directions.** If some genes of a pathway increase and others decrease, they partly or fully cancel out in the average. The
  plan assumes one direction.
- **Overlapping pathways.** A pathway that shares changed genes with a specified one also changes, so its detection does not count
  as false. `power` refers only to the specified pathways.
- **Effect size.** It must come from elsewhere, such as a similar study: the proportion of genes that changed, and by how much.
- **Not supported:** binary data, such as mutations, and the formula method.
