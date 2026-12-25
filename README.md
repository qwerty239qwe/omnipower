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

Both return a study with the same four methods.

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

- `Counts` needs raw counts. If the table holds only some features, pass `depth=`, the total
  reads per sample. With fewer than 10 features it is required.
- `groups` and `depth` must list the samples in the same order as the table.
- Without a pilot: `op.RNASeq(mean=50, dispersion=0.5, features=300)`.
- For counts, `rho` is the correlation of the true abundances, before counting noise, and you
  confirm that with `effect_scale="underlying"`.
- Missing values, and zeros in `LogNormal`, are errors. Fill them in or drop the features.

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
| Microbiome read counts | `Microbiome` | `mean`, `log_sd` |
| Metabolites | `Metabolomics` | `cv` |
| Proteins, cytokines | `Proteomics` | `cv` |
| Values already on a log scale, scores | `Normal` | `mean`, `sd` |
| Yes or no: carrying a mutation or a microbe | `Binary` | `p` |

`Counts` and `LogNormal` are the general versions of the first four. All but `Binary` work in both
functions, and all have `from_pilot`. The name picks the distribution, never the numbers: variation
differs too much between tissues and cohorts to guess.

```python
gut = op.Microbiome.from_pilot(taxa_table)
gut = op.Microbiome(mean=1000, log_sd=1.5, features=100)     # or without a pilot
```

`log_sd` is the SD of the natural log of a microbe's abundance between people. The typical microbe
had about 1.4 and 1.9 in two gut cohorts. Without a pilot, but with each microbe's own `log_sd`,
plans for those cohorts were 15 and 25 per group where 16 and 24 were needed. A published
*dispersion* will not do: turned into a log-normal spread, it gave 9 and 10.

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

- **`fold_change` is about typical values**, not averages: use medians, or log fold changes as limma
  reports them. In one real cohort, microbes changed 4-fold typically but only 2-fold on average,
  because a few people had very high values. Using the average gave far too low a power. For counts
  it is the change in true abundance: at very low counts a doubling looks smaller, about 1.4-fold at
  0.5 reads.
- **The pilot never supplies the effect**, only the variation. For counts and yes/no data, say
  which group is the `control`: its average is the starting level.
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

## The same people twice

Before and after treatment, tumour and normal tissue of one patient, or matched pairs:

```python
study = op.plan_comparison(op.Metabolomics(cv=0.6), fold_change=1.5, paired=True, within_person=0.5)
print(study.estimate_sample_size(power=0.8, method="formula"))      # 17 pairs
```

`n` is the number of pairs, also in `n_total` and `n_recruited`: if a pair is two matched people,
recruit twice as many. `within_person` says how alike a person's two measurements are when
nothing changes: the correlation between them, on logs for all but `Normal`. For counts it is that of
the true abundances: counting noise hides part of it, so 0.7 looks like 0.4 at 5 reads and 0.64 at 50. It decides how much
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
| Correlation | Continuous layers; with a pilot, not with `cutoffs` |
| Two groups | Continuous layers and `RNASeq`/`Counts` with nearly equal spreads and no pilot; `Binary` up to 600 per group |
| Pairs | Continuous layers with nearly equal spreads and no pilot |

## Limits

- Group comparisons cover two groups, or the same people twice. More groups or visits, before/after
  with a control arm, and adjusting for age, sex or batch are not covered.
- No paired studies of yes/no data.
- Yes/no features are simulated as independent of each other, even from a pilot.
- No extra zeros or "everything sums to 100%" effect for
  microbiome data.
- Intervals cover simulation error only, not doubt about the numbers you put in. Correlations from a pilot are pulled towards zero because small ones are noisy.
- Correlations between rare counts come out too weak from a pilot.
- The built-in test on counts finds too many false differences when counts are very low and one
  group is tiny: 19% instead of 5% with averages near 0.4 and 50 against 5 people. The result says
  so in a note.
- For microbes don't use `Counts(mean, dispersion)`: its gamma shape has far more near-zero values than
  real microbes and asks for too many people. Use `Microbiome`.
- No genotypes (0, 1 or 2 copies), copy number or methylation. `Binary` covers carrying a variant or
  not, in group comparisons only, without related people or ancestry.
- How common a yes/no feature is gets taken from the pilot at face value.
- Simulated samples all have the same depth.
- With `reliability` below 1 and a pilot, neighbours' links come out somewhat too weak, and a pilot's
  correlations may be too close for that much noise. A note says so. The links you specify are exact.
- Spearman p-values are slightly too small in small studies. With 25 people and 120 pairs,
  the chance of any false finding was about 6.7% instead of 5%. It gets worse with large panels:
  for 268 x 266 unrelated features, 12% of studies with 25 people reported something false, 8% with
  50 and 7% with 100. The reported `fdr` shows what is achieved, and a note warns when it is too high.
  Reaching your target power does not fix that.
- The formula is up to 10 points too optimistic when n is below about 20, the correlation is
  0.8 or more, and the correction is strict. Use simulation there.
- Large panels take a while to simulate: a sample size search over 268 x 266 features takes
  about a minute on a machine with 16 logical cores, and longer with your own `test` or correction function.
- Batch, diet, age or cell mix can link two layers without a direct connection. More people
  won't fix that.

## Checked on real data

`validation/real_cohorts.py` treats a real stool cohort as the whole population, repeats small
studies from it, and compares the share of ten real links found with the prediction (FDR 5%):

| 100 people | Yachida 2019 | Franzosa 2019 |
|---|---:|---:|
| **Actual power** | **75%** | **81%** |
| One partner each | 42% | 48% |
| The true number of links | 77% | 85% |
| Half that number | 69% | 80% |
| 40-person pilot, one partner each | 39% | 50% |
| 40-person pilot, the true number | 87% | 97% |
| 40-person pilot, half that number | 75% | 90% |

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

| Data | Per group | Found again | Predicted |
|---|---:|---:|---:|
| RNA-seq, psoriasis | 20 | 73% | 81% |
| RNA-seq, childhood Crohn's | 16 | 23% | 44% |
| Microbes, Franzosa | 20 | 77% | 74% |
| Metabolites, Franzosa | 20 | 66% | 68% |
| Tumour and normal, kidney (TCGA KIRC) | 20 pairs | 76% | 79% |
| Tumour and normal, thyroid (TCGA THCA) | 20 pairs | 75% | 79% |

In Yachida hardly anything was discovered, and it was not found again: 0-3% at 40 per group, where
20-52% was predicted. **Discovered changes are partly luck.** Those that only just reach significance
look larger than they are, and some are false. Expect the same if you take changes from a small
study: use smaller ones in your plan. In all these checks, common features were picked on the
whole cohort beforehand.

`validation/real_pairs.py` does the same for pairs, planning from 10 real pairs. Two stool samples of a
person, 5% of the features lowered in one:

| Data | Lowered | Plan, pairs | Really needed | Found with the plan |
|---|---|---:|---:|---:|
| Metabolites, iHMP | to a quarter | 32-40 | 35-37 | 77-83% |
| Microbes, iHMP | to a tenth | 9-27 | 14-15 | 49-98% |

Ten pairs are few: single pilots can be well off in either direction.

## Development

```
uv run pytest
uv run python validation/three_pair_example.py
uv run python validation/real_cohorts.py FOLDER     # see the file for the public data
uv run python validation/real_groups.py FOLDER
uv run python validation/real_pilots.py FOLDER KIND
uv run python validation/real_pairs.py FOLDER KIND
Rscript reference/spearman_bh.R      # only to regenerate the R references
Rscript reference/moderated_t.R
```
