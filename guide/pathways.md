# Pathways

A pathway analysis asks whether a group of genes changes together. That can take fewer people than finding the genes one by
one: many small changes in the same direction add up.

You need two things: a pilot, and lists of genes.

```python
import numpy as np
import pandas as pd
import omnipower as op

rng = np.random.default_rng(1)
genes = [f"GENE{i}" for i in range(600)]                    # your table: people x genes, raw counts
together = rng.normal(size=(30, 30)).repeat(20, axis=1)
counts = pd.DataFrame(rng.poisson(100 * np.exp(0.15 * together + 0.4 * rng.normal(size=(30, 600)))), columns=genes)
pathways = {f"Pathway {k}": genes[20 * k:20 * k + 20] for k in range(30)}

study = op.plan_comparison(op.RNASeq.from_pilot(counts), gene_sets=pathways,
                           changed_sets=["Pathway 3"], fold_change=1.4, changed_in_set=0.5)
print(study.estimate_power(n=30, simulations=200))
```

```text
n = 30 cases and 30 controls
  effect: fold change = 1.4
  power: 52.5% (95% CI 45.6% to 59.3%), 1 changed gene set(s)
  doubt from the pilot: power could be 19% to 96%
  false discovery rate: 5.5%
  30 test(s), correction: bh, alpha 0.05; limma's moderated t-test on each person's gene set scores
  method: simulation, 200 simulated studies
  note: assumes that 50% of the genes in a changed set change, all in the same direction
```

- **`gene_sets`** is a dict of names and genes. Use the same kind of gene ID as in your table.
- **`changed_sets`** are the pathways you expect to change. Leave it out if you don't know which; then `changed_fraction`, 5% if
  you don't say, are drawn at random.
- **`changed_in_set`** is the share of their genes that change, by `fold_change`. It is a guess, so try several.

`estimate_sample_size` and `estimate_detectable_effect` work as always. So do pairs, single cells, proteins and
metabolites.

## Read your gene sets from a file

MSigDB, Reactome and Enrichr offer GMT files:

```python
def read_gmt(path):
    with open(path, encoding="utf-8") as file:
        rows = [line.rstrip("\n").split("\t") for line in file]
    return {name: members for name, _, *members in rows}
```

Leave out very small and very large sets, for example below 15 and above 200 genes. Fewer tests also mean a milder
correction.

## Analyse your real data the same way

The plan gives every person one score per pathway, and compares the scores between groups. GSVA and ssGSEA work like that too.
The score here is the average z-score of the genes:

```python
depth = counts.sum(axis=1)
logs = np.log(counts.div(depth / depth.mean(), axis=0) + 0.5)       # 1. same depth for everyone, then logs
z = (logs - logs.mean()) / logs.std()                               # 2. over everyone in the study
scores = pd.DataFrame({name: z[members].mean(axis=1) for name, members in pathways.items()})    # 3. people x pathways
```

1. Give everyone the same depth and take logs. For metabolites and proteins take logs only; `Normal` values stay as they are.
2. Turn each gene into z-scores **over both groups together**, and all visits. Within each group apart, you would erase the very
   difference you look for. A gene that never varies counts as 0.
3. Average over the measured genes of each pathway. For pairs, do this per visit and then take the difference.
4. Compare the scores between the groups with the test that the plan names (limma's moderated t-test), and correct over all
   pathways you tested.

!!! warning "Many pathway tests find things that aren't there"
    Genes of a pathway rise and fall together, even when nothing differs between the groups. Tests that treat genes as independent
    take that for a finding. We split patients of the same kind at random, so that every pathway found was false:

    | Test | Studies that reported a pathway |
    |---|---:|
    | One score per person (this plan) | **1%** |
    | Over-representation in a list of genes | 73% |
    | Ranking all genes, as if independent | 100% |

    The last two were our own simple versions, not a published tool. If your tool permutes genes, or takes only a gene list, check it
    this way on your own controls.

To plan with another tool, give it as [your own test](tests.md#your-own-test). It gets all genes, and returns a p-value for each
gene set.

## A pilot is a must

How far genes move together decides the power, and only data can show it. Without a pilot, genes would be independent and power
would look far too high, so omnipower asks for one. Use your own people if you can, however few: ten of them beat
[a larger public study](pilots.md#can-a-public-study-be-the-pilot).

Take the range in the result seriously. A few shared patterns drive most pathways, so when a pilot gets those wrong, all of
them are off together. We checked this with [real pilots of 20 and 50 people](accuracy.md#pathways).

## What it can't do

- **Genes that go both ways.** Where some genes of a pathway go up and others down, they partly or fully cancel out in the
  average. The plan assumes one direction.
- **Pathways that overlap.** One that shares changed genes with yours truly changes too, so finding it does not count as false.
  `power` is only about the pathways you named.
- **Know the effect.** Look at a similar study: which share of the pathway's genes changed, and by how much?
- **Yes/no data**, such as mutations, and the formula engine.
