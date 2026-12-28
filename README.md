# omnipower

How many people do you need to find real links between two kinds of omics data, or real
differences between patients and controls?
Describe the data, describe the study, then ask.

**Early version.** It covers two questions, for data described by published numbers or learned
from a pilot table:

| Question | Function | Data |
|---|---|---|
| Which features correlate across two layers? | `plan_correlation` | Continuous, counts |
| Which features differ between two groups? | `plan_comparison` | Continuous, counts, yes/no |
| Does a polygenic score predict a trait or disease? | `plan_score` | A score, or the GWAS behind it |

All return a study with the same four methods.

## What the objects stand for

`op.RNASeq(...)`, `op.Proteomics(...)` and the like stand for a whole data set, as you expect it in controls. Their numbers
describe one gene or protein at a time, across people:

```python
import omnipower as op

op.RNASeq(mean=50, dispersion=0.3)                      # one gene
op.RNASeq(mean=50, dispersion=0.3, features=1000)       # 1,000 genes that are all alike: a rough idea only
op.RNASeq.from_reference("SRP071965")                   # the genes of a public study that you chose
```

With a table of similar data, `op.RNASeq.from_pilot(gene_table)` learns the numbers of every gene from it. Without one,
`op.list_references(op.RNASeq, tissue="blood")` lists public studies that come with the package. There are some for
`RNASeq`, `SingleCell`, `Microbiome`, `Metabolomics` and `Proteomics`. Plan with several: two labs' studies of one tissue
gave plans 1.6 times apart, and up to 3 times (`validation/references.py`). `validation/build_references.py` made them.

You rarely need to calculate these numbers. One typical number for all features is only a rough idea: in six real
data sets, such plans were too small, and 1.1 to 2 times as many people were needed
(`validation/one_value.py`).

## One pair

A metabolite and a cytokine, with an expected Spearman correlation of 0.4:

```python
import omnipower as op

study = op.plan_correlation(op.LogNormal(cv=0.6), op.LogNormal(cv=0.4), rho=0.4)

print(study.estimate_sample_size(power=0.8, method="formula"))    # instant
print(study.estimate_power(n=40, simulations=50))                 # simulated
```

## Two omics layers

Every feature of one layer is tested against every feature of the other, correcting for
all the tests:

```python
proteins = op.LogNormal(cv=0.5, features=30)
metabolites = op.LogNormal(cv=0.6, features=20)

# 10% of the metabolites have a partner; we don't know which
study = op.plan_correlation(proteins, metabolites, rho=0.5, partner_fraction=0.1)
curve = study.estimate_power_curve(n=[50, 75, 100], simulations=50)
curve.first_crossing(power=0.8)
curve.plot()                                     # a matplotlib chart
curve.rows()                                     # ready for pandas.DataFrame

# Or name the links, and ask about several strengths at once
study = op.plan_correlation(
    op.Normal(features=["IL6", "TNF", "CRP"]), op.Normal(features=["lactate", "citrate"]),
    pairs={("IL6", "lactate"): 0.5, ("CRP", "citrate"): -0.3},
)
result = study.estimate_power(n=80, cutoffs=[0.3, 0.5], simulations=50)
result.by_cutoff[0.5].power                      # share of the strong links found
result.fdr                                       # share of findings that are false
```

Use at least the default 1,000 simulations for real answers; these examples use 50 to be quick.

What could a study of 60 people detect? Leave out `rho`:

```python
study = op.plan_correlation(op.Normal(), op.Normal())
study.estimate_detectable_effect(n=60, method="formula").effect
```

## One feature, several partners

One cytokine linked to 10 of 200 metabolites:

```python
cytokine = op.LogNormal(cv=0.6)
panel = op.LogNormal(cv=0.6, features=200)
study = op.plan_correlation(cytokine, panel, rho=0.4, partners=10)
study.estimate_power(n=80, simulations=50)
```

Nobody knows `partners` before the experiment. It is an assumption, like `rho`:

- **Published studies:** if they found about 10, use 10. Treat it as rough.
- **The least worth finding:** "worthwhile if there are at least 5".
- **Try a range**, and see how much the answer moves:

```python
for partners in (1, 5, 20):
    study = op.plan_correlation(cytokine, panel, rho=0.4, partners=partners)
    print(partners, study.estimate_power(n=80, simulations=50).power)
```

**If unsure, guess low.** With the default correction, fewer real links make each one harder to
find, so a low guess gives a larger, safer study. It can be much larger than needed: in two real
gut cohorts, one partner each asked for about 155 people where 100 to 110 were enough.

With two large layers, `partner_fraction` of the smaller layer have `partners` each in the
larger one. Partners are shared if there are not enough to go round. `pairs` can also name
several partners for one feature.

## Learning from a pilot

Samples in rows, features in columns:

```python
taxa = op.Counts.from_pilot(taxa_table)                       # raw counts
mets = op.LogNormal.from_pilot(mets_table, groups=groups)     # differences between groups removed

study = op.plan_correlation(taxa, mets, rho=0.4, partner_fraction=0.1, partners=3,
                            effect_scale="underlying")
study.estimate_power(n=100, simulations=50)
```

A pilot supplies how much features vary and how they correlate **within** a layer. It never
supplies `rho` or `partners`: small pilots exaggerate both.

- Plans for groups and pairs also show how far off they could be because the pilot is small: `power_range`, and
  `n_range` for a sample size.
- `Counts` needs raw counts. If the table holds only some features, pass `depth=`, the total
  reads per sample. With fewer than 10 features it is required.
- `groups` and `depth` must list the samples in the same order as the table.
- Without a pilot: `op.RNASeq(mean=50, dispersion=0.5, features=300)`.
- For counts, `rho` is the correlation of the true abundances, before counting noise, and you
  confirm that with `effect_scale="underlying"`.
- Missing values are errors, except in `LogNormal` layers such as `Proteomics`: leave values too low to
  detect as NaN there, not zero. See [What the instrument does](#what-the-instrument-does).

**Test your real data with the same p-values:** `rho, p = op.spearman_test(taxa_table, mets_table)`. The usual
ones find too many false links in small studies of large panels, above all between features that repeat a value, such as
zero or yes and no.

**Power counts the links you specify.** With a pilot, a link can also bring weaker real links.
If IL6 is linked to a metabolite and TNF follows IL6, TNF is weakly linked to it too. Finding
that is not a false discovery, and missing it does not lower your power. To count every real
link above some strength, use `cutoffs=[0.3]`.

**Which neighbours come along?** Those of the feature with several partners, not those of the
partners. If both ends have one partner, it is the neighbours in the pilot layer. This is a
simplification: one cytokine with 10 partners in a metabolite pilot links those 10 and no
others, so include in `partners` any similar metabolites you expect to follow.

**When neighbours do come along, count direct partners only.** Each one makes the correction
more lenient, so counting them again in `partners` makes power look too high.

## Pick the layer named after your data

| Your data | Layer | You give, without a pilot |
|---|---|---|
| Bulk RNA-seq read counts | `RNASeq` | `mean`, `dispersion` |
| Single-cell RNA-seq, one cell type | `SingleCell` | `mean` per cell, `dispersion`, `cells` |
| Microbiome read counts | `Microbiome` | `mean`, `log_sd` |
| Metabolites | `Metabolomics` | `cv` |
| Proteins, cytokines | `Proteomics` | `cv` |
| Values already on a log scale, scores | `Normal` | `mean`, `sd` |
| Yes or no: carrying a mutation or a microbe | `Binary` | `p` |
| Variants: 0, 1 or 2 copies | `Genotype` | `maf` |

`Counts` and `LogNormal` are the general versions of the first five. `Binary` works only in
`plan_comparison`, `Genotype` only in `plan_correlation`, the others in both. All have `from_pilot`. The name picks the distribution, never the numbers: variation
differs too much between tissues and cohorts to guess.

```python
gut = op.Microbiome.from_pilot(taxa_table)
gut = op.Microbiome(mean=1000, log_sd=1.5, features=100)     # or without a pilot
```

`log_sd` is the SD of the natural log of a microbe's abundance between people. The typical microbe
had about 1.4 and 1.9 in two gut cohorts. Without a pilot, but with each microbe's own `log_sd`,
plans for those cohorts were 15 and 25 per group where 16 and 24 were needed. A published
*dispersion* will not do: turned into a log-normal spread, it gave 9 and 10.

## Variants and another layer

```python
study = op.plan_correlation(op.Genotype(maf=0.3), op.Proteomics(cv=0.5), beta=0.4)
print(study.estimate_sample_size(power=0.8, method="formula"))
```

`beta` is the change per copy of the variant, in SDs of the trait (of its log, for `LogNormal` and
counts), as genetic studies report it. Name several with `betas={("rs1", "IL6"): 0.4}`. The test is
linear regression on the number of copies. For counts, add `effect_scale="underlying"`;
their abundances are log-normal here, so that `beta` is a straight slope on the log scale.

With a rare allele, a small study may have no carriers at all. The formula and the simulation both
count that as a miss.

For a genome-wide study, plan one variant at the genome-wide threshold: `alpha=5e-8`. Variants are
independent of each other, so list one per block of variants inherited together. People are
unrelated and of one ancestry.


## Polygenic scores

```python
score = op.PolygenicScore(heritability=0.3, gwas_n=100_000)      # what this GWAS should give: R2 = 10%
op.plan_score(score).estimate_sample_size(method="formula")      # people needed to show that it predicts
score.estimate_gwas_size(r2=0.15)                                # GWAS needed for a better one

op.plan_score(op.PolygenicScore(odds_ratio=1.5), ratio=2)        # a disease; odds per SD of the score
```

Or give `r2`, or `odds_ratios` (`betas` for a trait) per variant with their `maf`, the frequency of the allele that
the ratio counts. Such scores are planned as whole copies of each variant, not as a bell curve. For a disease with
`heritability`, add `prevalence` and `gwas_n=(cases, controls)`. The R2 from a GWAS is a best case: for schizophrenia
the formula expects 11.5%, and 7.3% was found. Not covered: rare variants, and whether a score adds to age or sex.

## Single cells

```python
blood = op.SingleCell(mean=0.5, dispersion=0.1, cells=100, features=1000)
study = op.plan_comparison(blood, fold_change=1.5)
print(study.estimate_power(n=20, simulations=50))
```

**`n` counts donors, not cells.** The cells of one type are added up per donor, and donors are
compared. Treating cells as people instead made 14-41% of genes look significant in real blood
cells where nothing differed. More cells per donor remove noise only up to a point; after that only
more donors help. Try several `cells` to see where that is.

If donors will differ in their number of cells, give a list from a similar study, e.g.
`cells=[30, 85, 140]`. Don't give the average: donors with few cells cost more than donors with many
bring. For B cells of real donors, the average promised 88% where 70% was found; the list, 75%.

`mean` is the average count per cell and `cell_dispersion` how much one donor's cells differ. It was
about 0.5 for the typical gene in blood, which is the default. Extra zeros are not needed: once cells are
added up, counting noise explains them.

From a pilot, with a table of cells x genes (scipy sparse is fine) for one cell type:

```python
layer = op.SingleCell.from_pilot(cell_table, donor=donor, cells=200)    # plan 200 cells per donor
```

If every donor has cells in both of two `groups`, the layer is for `paired=True`. Drop rare genes first.

## What the instrument does

```python
low = op.Proteomics(cv=0.5, missing=0.3, features=200)       # 30% too low to detect
gut = op.Microbiome(mean=1000, log_sd=1.5, absent=0.4, features=100)    # 40% don't carry it
whole = op.Microbiome.from_pilot(taxa_table, compositional=True)        # reads are shares of a total
```

- **`missing`** is for values missing *because* they are low. The built-in tests fill in half of the lowest
  value measured, a common choice; your own test sees NaN and can do better. `from_pilot` learns it from
  NaN. For values missing by chance, use `dropout`. In `plan_correlation`, add
  `effect_scale="underlying"`: the effect is that before low values go missing, which weakens it.
- **`absent`** is for microbes some people don't have at all. `mean` and `log_sd` then describe carriers. A pilot
  already includes this in its `log_sd`.
- **`compositional`** is for tables with *all* microbes. If one blooms, the others get fewer reads and look
  reduced. Finding those counts as false, and `fdr` shows how bad it gets: with the most common
  microbe growing tenfold, over 90% of findings were false. More people make that worse, not better.
  It works in `plan_comparison`, where you can pass your own `test` to try a remedy. Give a pilot if
  you can: people's real shares are then used, which are not log-normal.

## Comparing two groups

```python
cytokine = op.plan_comparison(op.LogNormal(cv=0.6), fold_change=1.5)
print(cytokine.estimate_sample_size(power=0.8, method="formula"))   # 31 cases, 31 controls

mutation = op.plan_comparison(op.Binary(p=0.2), odds_ratio=2.5)
mutation.estimate_power(n=100, method="formula")
```

`n` is always the number of cases with usable data. Give `ratio=2` for two controls per case, or
`n_controls=90` if you already have your controls.

| Data | Layer | Effect | Built-in test |
|---|---|---|---|
| Scores, log-transformed values | `Normal` | `cohens_d` | t-test |
| Metabolites, proteins, cytokines | `LogNormal` | `fold_change` | t-test on logs |
| RNA-seq genes, taxa | `Counts` | `fold_change` | t-test on logs |
| Mutation, carriage | `Binary` | `odds_ratio` | Fisher's exact test |

With many features, give one size and the share that changes, or name the features:

```python
genes = op.Counts.from_pilot(taxa_table, groups=groups, control="control")
study = op.plan_comparison(genes, fold_change=2, changed_fraction=0.1)
study.estimate_power(n=20, simulations=50)

panel = op.LogNormal(cv=0.6, features=["IL6", "TNF", "CRP"])
study = op.plan_comparison(panel, fold_changes={"IL6": 1.5, "TNF": 2})
study.estimate_power(n=20, simulations=50)
```

- **`fold_change` is a ratio**, cases divided by controls. From a log2 fold change use `2**logFC`: +0.5 entered as it is
  would mean halved.
- **It is about typical values**, not averages: use medians, or limma's log fold changes turned into ratios.
  In one real cohort, microbes changed 4-fold typically but only 2-fold on average,
  because a few people had very high values. Using the average gave far too low a power. For counts
  it is the change in true abundance: at very low counts a doubling looks smaller, about 1.4-fold at
  0.5 reads.
- **The pilot never supplies the effect**, only the variation. For counts, yes/no data and tables with
  values too low to detect, say which group is the `control`: its average, or its share of missing
  values, is the starting level.
- **If features clearly differ in spread**, as in any pilot, the t-test is limma's, which shares
  variances between features. If you give one `cv` or `dispersion` for all, or nearly equal ones,
  it is an ordinary t-test, because sharing would look better than it does on real data.
- **Small pilots are uncertain**, and power allows for it: every simulated study draws spreads that
  could be the true ones. Taken at face value, a 6-person pilot can triple the power.
- **DESeq2 may need fewer people** than shown here for the same share of genes. In small trials
  with 5 to 12 per group it found more, but roughly 10-20% of its findings were false, not 5%.
- **Your own test** is `test(cases, controls)`, returning `{feature: p-value}`.
- **What could we detect?** Leave out the effect and call `estimate_detectable_effect`.
- **Formula:** needs a single feature, `"bonferroni"` or `None`, no pilot (except for `Binary`),
  and features with nearly equal spread.
  For counts it also needs averages of at least 3, dispersion up to 1.5 and 5 people per group.
- **Fisher's power zigzags:** 31 cases can be enough while 32 are not. The formula checks nearby
  sizes and tells you; a simulated search may miss the smallest.

## Pathways

```python
pathways = {"Interferon": ["IFIT1", "ISG15", "MX1"], "Cell cycle": ["CDK1", "CCNB1", "MKI67"]}  # e.g. from a GMT file
study = op.plan_comparison(op.RNASeq.from_pilot(gene_table), gene_sets=pathways,
                           changed_sets=["Interferon"], fold_change=1.3, changed_in_set=0.5)
```

Every person gets one score per pathway, the average z-score of its genes (z over everyone in the study, not within each group), and the scores are compared, much as with GSVA.
It needs a pilot, because how far genes move together decides the power. We split real
patients at random, so that nothing differed: simple tests that treat genes as independent still reported a
pathway in 72% to 100% of the splits, this one in 1%.

## The same people twice

Before and after treatment, tumour and normal tissue of one patient, or matched pairs:

```python
study = op.plan_comparison(op.Metabolomics(cv=0.6), fold_change=1.5, paired=True, within_person=0.5)
print(study.estimate_sample_size(power=0.8, method="formula"))      # 17 pairs
```

`n` is the number of pairs, also in `n_total` and `n_recruited`: if a pair is two matched people,
recruit twice as many. `within_person` says how alike a person's two measurements are when
nothing changes: the correlation between them, on logs for all but `Normal`. For counts it is that of
the true abundances: counting noise hides part of it, so with a dispersion of 0.5, 0.7 looks like 0.4 at 5 reads and 0.64 at 50. It decides how much
pairing helps. The study above needs 31 + 31 separate people, or:

| `within_person` | Pairs |
|---|---:|
| 0.2 | 26 |
| 0.5 | 17 |
| 0.8 | 8 |

In real data the typical value was about 0.5 for stool metabolites and 0.1 to 0.5 for stool microbes
at two visits, and only 0.1 to 0.3 for tumour against normal tissue. Better, learn it from a pilot of
people measured twice:

```python
layer = op.Metabolomics.from_pilot(repeat_table, groups=visit, person=person)
study = op.plan_comparison(layer, fold_change=1.5, paired=True, changed_fraction=0.1)
study.estimate_power(n=20, simulations=50)
```

- The test is the paired t-test, or limma's version of it, on the same scales as above.
- `cohens_d` is in SDs between people, not SDs of the change (often written *d*z), which some other
  tools ask for.
- For counts, also give `control=`: the visit that sets the starting level.
- With your own `test(cases, controls)`, position k in both belongs to the same pair, and `cases`
  holds the changed half.
- **Before and after without a control group cannot show that the treatment caused the change.**
  Time, diet or a second measurement can do the same.

### With a control arm

So measure untreated people twice as well, and compare the changes:

```python
study = op.plan_comparison(op.Metabolomics(cv=0.6), fold_change=1.5, paired=True, control_arm=True,
                           within_person=0.5)
print(study.estimate_sample_size(power=0.8, method="formula"))
```

`n` is now the treated people; `ratio` or `n_controls` sets the controls. `fold_change` is the change
beyond that of the controls. Expect about twice as many people in *each* arm as pairs without
controls. Comparing only the "after" values needs fewer people if `within_person` is below 0.5. Your own
`test(treated, controls)` gets a table of people x (before, after) for each feature.

## What to prepare

| You need | Where to get it |
|---|---|
| Number of features in each layer | Your assay |
| The weakest correlation or difference worth finding | Your judgement; try several |
| Share of features that change; or that have partners, and how many each | A guess; try several, and lean low |
| Variation and correlation within a layer | A pilot table, if you have one |
| Assay reliability, if known | Repeated or QC samples |

Spearman uses only ranks, so for continuous layers `cv`, `mean` and `sd` matter only if you
supply your own test. For counts, `mean` and `dispersion` always matter.

## Effects from a paper or a pilot

Effects are reported because they reached significance, and those are too large on average. A plan
built on them is too small. `shrink_effects` corrects them:

```python
betas = op.shrink_effects(betas={("rs1", "IL6"): 0.5, ("rs2", "TNF"): 0.4},
                          p_values={("rs1", "IL6"): 1e-9, ("rs2", "TNF"): 3e-6},
                          cutoff=1e-5)
genes = op.Genotype(maf=0.3, features=["rs1", "rs2"])
op.plan_correlation(genes, op.Proteomics(cv=0.5, features=["IL6", "TNF"]), betas=betas)
```

It takes any effect under the name that the plan uses (`fold_changes`, `rho`, ...). `p_values` are
those of the original study, unadjusted, and `cutoff` is the largest one it would have reported:
0.05 / tests for Bonferroni, or about the largest p-value among the findings for an FDR.

**Plan with both, the reported and the corrected effects.** The correction helps when the original study had
little power for what it found, and shrinks too much when it had plenty. The share of features that were
significant hints at that but cannot settle it. In ten real comparisons it was the better guess where few were, and mostly the
worse one where a third or more were; `validation/shrinkage.py` shows a grid of simulated ones. It corrects for the
cutoff only, not for picking the best of several variants or models.

## Is 0.4 the real correlation, or the measured one?

Assay noise weakens correlations. If you give `reliability` (the share of variance that is
signal), you must also say which one you mean:

```python
def people(scale):
    study = op.plan_correlation(op.Normal(), op.Normal(), rho=0.4,
                                reliability=(0.8, 0.6), effect_scale=scale)
    return study.estimate_sample_size(method="formula").n

people("underlying")   # the real link is 0.4, but noise hides part of it: about 100
people("observed")     # 0.4 is what gets measured, noise included: about 50
```

A correlation from a comparable published study is usually `"observed"`.

## Write it up

`print(result.summarize())` puts a result into full sentences for a grant application or a methods section, with a table of
every assumption. It says for each whether you chose it, left it at its default, or took it from a pilot or public study.

## Keep a record

`result.to_dict()` holds the design, seed, package version, sizes, error rates, standard errors and notes, ready for
`json.dump`. Add `replicates=True` for the scores of every simulated study. Of a pilot it keeps averages and spreads
per feature, and no person's values.

## Multiple testing

`correction` can be `"bh"` (default) or `"by"` to limit the share of false findings,
`"bonferroni"` or `"holm"` to limit the chance of any, or `None`. You can also pass a
function that turns p-values into adjusted p-values:

```python
op.plan_correlation(proteins, metabolites, rho=0.5, correction="holm")
op.plan_correlation(proteins, metabolites, rho=0.5, correction=lambda p: (p * 100).clip(0, 1))
```

## Your own test

```python
from scipy.stats import pearsonr

def my_test(x, y, pairs):
    return {(a, b): pearsonr(x[a], y[b]).pvalue for a, b in pairs}

study = op.plan_correlation(op.Normal(), op.Normal(), rho=0.4, test=my_test)
study.estimate_power(n=50, simulations=50)
```

## Simulation or formula

`method="simulation"` always works and is the default. `method="formula"` is usually instant, but needs
the built-in test and either a single test, `"bonferroni"` or `None`. Otherwise it raises an error;
it never switches for you. It covers:

| Study | Formula for |
|---|---|
| Correlation | Continuous layers and `Genotype`; with a pilot, not with `cutoffs` |
| Two groups | Continuous layers and `RNASeq`/`Counts`/`SingleCell` with nearly equal spreads and no pilot; `Binary` up to 600 per group |
| Pairs, also with a control arm | Continuous layers with nearly equal spreads and no pilot |

There is no formula for layers with `missing` values, and none for `Microbiome`.

## Limits

- Group comparisons cover two groups, or the same people twice. More groups or visits, and adjusting
  for age, sex, batch or the starting value are not covered.
- No paired studies of yes/no data.
- Yes/no features are simulated as independent of each other, even from a pilot.
- Single cells: one cell type is studied at a time, and a list of `cells` is replaced by one typical
  number. For correlations, `rho` is that of the averages of the cells sampled. A pilot with fewer
  cells per donor than the study gives cautious plans.
- `compositional` covers the shift that real changes cause, not the correlations that shares cause
  between microbes.
- The 95% intervals cover simulation error only. `power_range` and `n_range` add the doubt from a small pilot, for groups and
  pairs. Nothing covers doubt about the effect you put in. Correlations from a pilot are pulled towards zero because small ones are noisy.
- Correlations between rare counts come out too weak from a pilot.
- The built-in test on counts finds too many false differences when counts are very low and one
  group is tiny: 19% instead of 5% with averages near 0.4 and 50 against 5 people. The result says
  so in a note.
- For microbes don't use `Counts(mean, dispersion)`: its gamma shape has far more near-zero values than
  real microbes and asks for too many people. Use `Microbiome`.
- No copy number or methylation. Variants don't work in group comparisons, except as `Binary`
  (carried or not), and relatives and ancestry are not modelled.
- How common a yes/no feature is gets taken from the pilot at face value.
- Simulated samples all have the same depth.
- With `reliability` below 1 and a pilot, neighbours' links come out somewhat too weak, and a pilot's
  correlations may be too close for that much noise. A note says so. The links you specify are exact.
- A public study is a poor stand-in for a pilot: plans were typically off by a factor of 1.6, against 1.15 with 10 people of
  the same cohort, and the range doesn't show it.
- Plans for pathways are rough: typically 13 to 20 points off in real cohorts, even with 50 people in the pilot.
- Plans for links assume the p-values of `omnipower.spearman_test`. Those of scipy and pandas are too small far
  out: with 25 people and 268 x 266 unrelated features, 11% of studies reported something false instead of 5%,
  and all of them when 80% of the values were zero. If you test your own tables, their row names must agree.
- The formula is up to 10 points too optimistic when n is below about 20, the correlation is
  0.8 or more, and the correction is strict. Use simulation there.
- Large panels take a while to simulate: on a machine with 16 logical cores a sample size search took about
  20 seconds for 268 x 266 features, and minutes for 5,000 genes from a pilot. Your own `test` or correction
  function takes longer. A search gives sizes whose power is clearly too low or too high fewer simulations, but
  at least 100. The size it settles on is always confirmed with all of them.
- Batch, diet, age or cell mix can link two layers without a direct connection. More people
  won't fix that.

## Checked on real data

`validation/real_cohorts.py` treats a real stool cohort as the whole population, repeats small
studies from it, and compares the share of ten real links found with the prediction (FDR 5%):

| 100 people | Yachida 2019 | Franzosa 2019 |
|---|---:|---:|
| **Actual power** | **74%** | **80%** |
| One partner each | 39% | 46% |
| The true number of links | 76% | 84% |
| Half that number | 68% | 79% |
| 40-person pilot, one partner each | 37% | 46% |
| 40-person pilot, the true number | 86% | 96% |
| 40-person pilot, half that number | 74% | 89% |

The "true number" counts every link of 0.3 or more, neighbours included, which nobody knows in
advance. These are two gut cohorts mixing patients and healthy people, not proof for other data.

`validation/real_groups.py` splits real healthy people into two groups and multiplies 5% of the
metabolites by 3 in one of them. Share of those found:

| Per group | Yachida: found | Predicted | From 20-person pilots | Franzosa: found | Predicted |
|---|---:|---:|---:|---:|---:|
| 10 | 13% | 10% | 11% (6-16%) | 9% | 7% |
| 25 | 55% | 58% | 57% (46-68%) | 53% | 53% |
| 50 | 85% | 86% | 88% (85-93%) | | |

"Predicted" uses all the healthy people as the pilot, so it only checks the method. The 20-person
pilots are tested on other people; the range is over ten pilots. A 1.5-fold change was barely
detectable: at most 11% found at 50 per group.

`validation/real_pilots.py` plans a whole study from 20 people, aiming for 80%, then tries it on the
other people of the same cohort. 5% of the features are lowered by a known amount. Five pilots each:

| Data | Lowered | Plan, per group | Really needed | Found with the plan |
|---|---|---:|---:|---:|
| RNA-seq, psoriasis | by half | 15-17 | 16-17 | 77-82% |
| RNA-seq, childhood Crohn's | by half | 16-32 | 25-27 | 63-86% |
| Microbes, Yachida | to a tenth | 14-15 | 16-17 | 73-78% |
| Microbes, Franzosa | to a tenth | 16-32 | 23-29 | 48-93% |
| Metabolites, Yachida | to a quarter | 29-35 | 29-34 | 77-87% |

Three more cases needed more people than the cohort had left. With as many as there were, metabolites
in Franzosa found 71-75% (predicted 68-79%), and yes/no microbe carriage found 32-36% (30-38%) and
71-73% (63-72%).

Real differences between patients and controls are harder to judge, as nobody knows the truth. The
same scripts split each cohort into three separate groups of people: a pilot of 10 + 10 (or 10
pairs), a discovery group, whose significant features and their changes are what the plan expects,
and an evaluation group, where small studies look for those features again. Averages of five splits:

| Data | Significant | Per group | Found again | Predicted | After `shrink_effects` |
|---|---:|---:|---:|---:|---:|
| Microbes, Yachida | 0-7% | 40 | 0% | 40% | 2% |
| Metabolites, Yachida | 0-6% | 40 | 1% | 31% | 5% |
| RNA-seq, childhood Crohn's | 7-30% | 16 | 23% | 44% | 21% |
| Metabolites, Franzosa | 36-42% | 20 | 66% | 68% | 49% |
| Tumour and normal, thyroid (TCGA THCA) | 44-55% | 20 pairs | 75% | 79% | 64% |
| Microbes, Franzosa | 56-64% | 20 | 77% | 74% | 60% |
| Tumour and normal, kidney (TCGA KIRC) | 59-69% | 20 pairs | 76% | 79% | 70% |
| RNA-seq, psoriasis | 63-70% | 20 | 73% | 81% | 73% |

**Discovered changes are partly luck**, and more so the rarer they are. Those that only just reach
significance look larger than they are, and some are false. `shrink_effects` puts that right where
discoveries were rare, and overdoes it where a third or more of the features differed. In all these
checks, common features were picked on the whole cohort beforehand.

`validation/real_pairs.py` does the same for pairs, planning from 10 real pairs. Two stool samples of a
person, 5% of the features lowered in one:

| Data | Lowered | Plan, pairs | Really needed | Found with the plan |
|---|---|---:|---:|---:|
| Metabolites, iHMP | to a quarter | 32-40 | 35-37 | 77-83% |
| Microbes, iHMP | to a tenth | 9-27 | 14-15 | 49-98% |

Ten pairs are few: single pilots can be well off in either direction. Averages of 24 pilots, with the
same script and the same changes:

| Data | Pilot | 15 pairs: found | Predicted | 20 + 20, control arm: found | Predicted |
|---|---:|---:|---:|---:|---:|
| Metabolites | 10 pairs | 47% | 53% | 36% | 44% |
| Metabolites | 30 pairs | 47% | 45% | 35% | 38% |
| Microbes | 10 pairs | 82% | 76% | 61% | 65% |
| Microbes | 30 pairs | 82% | 76% | 62% | 58% |

So a pilot of 10 pairs can promise somewhat too much, and one of 30 hardly does.

**The range for a small pilot.** `validation/pilot_range.py` draws 540 pilots of 10, 20 or 40 people from these cohorts and checks
the ranges they give against the truth in the whole cohort. `power_range` held it 86% of the time (76-92% per data set), and
93% of the time within 3 points. `n_range` held it 87% of the time, in the 411 where the n really needed is known. Misses were more often too hopeful than too cautious.

**Other tools.** `validation/other_tools.py` gives ten R packages the same pilots of 20 people and the same true effects. Points
of power that predictions were off, on average:

| Tool | RNA-seq | Metabolites | Microbes | Metabolites, two visits | Microbes, two visits |
|---|---:|---:|---:|---:|---:|
| omnipower | 5.4 | 5.6 | 7.3 | 3.5 | 6.1 |
| FDRsamplesize2 | 5.2 | 6.3 | 6.8 | 4.2 | 7.5 |
| ssize.fdr | 5.7 | 6.8 | 7.5 | 3.3 | 8.5 |
| pwr, pwrFDR | 16 | 10 | 13 | 15 | 13 |

The first three tie. `PROPER` was a little closer for RNA-seq (3.5) if you analyse with edgeR, and `powerEQTL` as good for variants.
`guide/accuracy.md` has all of them.

`validation/real_variants.py` uses 360 Europeans with known genotypes and gene expression (1000 Genomes,
GEUVADIS). With 20 variants x 20 genes and known betas added:

| `beta` | 50 people: found | Predicted | 100: found | Predicted | 200: found | Predicted |
|---|---:|---:|---:|---:|---:|---:|
| 0.5 | 5% | 4% | 31% | 29% | 72% | 71% |
| 0.8 | 42% | 39% | 80% | 79% | 96% | 96% |

Real links, picked in half of the people and looked for in the other half, were found 64% of the time
with 60 people. 81% was predicted from the betas as they were, and 59% after `shrink_effects`.

`validation/real_cells.py` uses blood cells of 8 lupus patients, 4 against 4, with 5% of the genes halved:

| Cells per donor | Cell type | Found | Predicted, pilot of 100 cells | Pilot of 20 cells |
|---:|---|---:|---:|---:|
| 50 | CD4 T | 24% | 13% | 7% |
| 50 | Monocytes | 10% | 6% | 1% |
| 50 | B | 14% | 9% | 5% |
| 100 | CD4 T | 57% | 52% | 36% |
| 100 | Monocytes | 42% | 35% | 20% |
| 100 | B | 38% | 39% | 29% |

The pilot is the same 8 donors, so this checks the arithmetic of cells, not how well a pilot speaks for
other donors. `validation/real_donors.py` does that, with 980 donors (OneK1K). Pilots are 20 donors, studies
are 10 + 10 others, and 5% of the genes are halved. Averages of eight pilots:

| Cells per donor in the study | Cell type | Found | Predicted, pilot of 100 cells | Pilot of 20 cells |
|---:|---|---:|---:|---:|
| 20 | CD4 T | 37% | 38% | 36% |
| 20 | NK | 38% | 42% | 39% |
| 20 | B | 33% | 36% | 34% |
| 100 | CD4 T | 93% | 93% | 82% |
| 100 | NK | 93% | 94% | 86% |
| 100 | B | 91% | 91% | 81% |

Pilots of 10 donors did as well. With every cell there is, donors differ in their number of cells:

| Cell type, cells per donor (middle half) | Found | Predicted from the average number | From the list | From a pilot as uneven |
|---|---:|---:|---:|---:|
| CD4 T, 334-580 | 98% | 97% | 97% | 94% |
| NK, 98-204 | 92% | 96% | 95% | 91% |
| B, 42-103 | 70% | 88% | 75% | 73% |

`validation/real_assays.py` hides the lowest 30% of complete metabolites, and lets common microbes grow
tenfold at a fixed number of reads. Pilots are 20 other people, six for the microbes:

| Metabolites, about 20 per group | Found | Predicted | If `missing` is left out |
|---|---:|---:|---:|
| Yachida | 62% | 68% | 82% |
| Franzosa | 80% | 75% | 90% |

| Microbes that grow | False findings, real | Predicted | Without `compositional` |
|---|---:|---:|---:|
| The most common one | 91-98% | 71-99% | 4-7% |
| The three most common | 98-99% | 98-99% | 4-7% |
| Numbers 6 to 8, Yachida | 45% (42-48%) | 45% (28-61%) | 5% |
| Numbers 6 to 8, Franzosa | 70% (61-92%) | 85% (64-95%) | 5% |

For `absent`, it takes microbes that 20-80% of people carry, and describes each by its `mean` and
`log_sd` among carriers and by `absent`, with 5% of them lowered:

| Cohort, per group | Lowered to | Found | Predicted | If `absent` is left out |
|---|---|---:|---:|---:|
| Yachida, 63 | a tenth | 42% | 38% | 98% |
| Yachida, 63 | a hundredth | 71% | 79% | 100% |
| Franzosa, 28 | a tenth | 17% | 22% | 86% |
| Franzosa, 28 | a hundredth | 49% | 67% | 100% |

## Development

```
uv run pytest
uv run python validation/three_pair_example.py
uv run python validation/real_cohorts.py FOLDER     # see the file for the public data
uv run python validation/false_links.py [FOLDER]    # are links found when there are none?
uv run python validation/real_groups.py FOLDER
uv run python validation/real_pilots.py FOLDER KIND
uv run python validation/real_pairs.py FOLDER KIND [PAIRS]
uv run python validation/real_variants.py FOLDER
uv run python validation/real_cells.py FOLDER
uv run --with h5py python validation/real_donors.py FOLDER KIND
uv run python validation/real_assays.py FOLDER
uv run python validation/other_tools.py FOLDER KIND WORK [R_LIBRARY]   # the same plans by ten R packages
uv run python validation/pilot_range.py FOLDER KIND PEOPLE             # is the range for a small pilot right?
uv run python validation/accuracy.py                # sums up validation/results, which those scripts fill
uv run python validation/one_value.py FOLDER [KIND]  # what if all features get the same numbers?
uv run python validation/references.py              # how far apart are plans from different labs?
uv run python validation/shrinkage.py
uv run python validation/check_package.py
Rscript reference/spearman_bh.R      # only to regenerate the R references
Rscript reference/moderated_t.R
```
