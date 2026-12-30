# Validation

Real datasets served as the population. Small studies were drawn from them, and their results were compared with the predictions of
omnipower.

![Predicted against observed power. Most points lie close to the diagonal; five discoveries lie far below it.](img/accuracy.svg)

- **Known effects:** predictions are close to the observed power. Over 98 comparisons, the average error was 3.1 percentage points. 80% were within 5
  points and 97% within 10. The largest error was 19 points.
- **Effects taken from a discovery study:** the power can be greatly overestimated, by about 40 points at worst.
- **Small pilots:** a single plan can be well off. The reported range contained the truth in 86% of checks.
- **Formulas:** they agree with R's `pwr` for all designs that both cover.

Half of the 98 comparisons are single-cell studies. The average error of the other half was 3.7 points. By type of study:

| Study | Comparisons | Average error (points) | Within 10 points | Largest error |
|---|---:|---:|---:|---:|
| Two groups | 16 | 2.3 | 100% | 7 |
| Paired | 8 | 4.9 | 100% | 8 |
| Cross-omics correlation | 8 | 3.1 | 100% | 5 |
| Genetic association | 6 | 1.5 | 100% | 3 |
| Single cells | 48 | 2.4 | 98% | 11 |
| Missing values and microbiome data | 12 | 6.4 | 83% | 19 |

Many comparisons share a cohort, so these results are descriptive and not a guarantee. Plans with deliberately wrong inputs, made to
measure their effect, are not included.

## Achieved power

Plans for 80% power from pilots of 20 participants were tested on *other* participants of the same cohort. 5% of the features were changed by a
known amount.

| Data | Planned n per group | n needed | Power achieved by the plan |
|---|---:|---:|---:|
| RNA-seq, psoriasis | 15-17 | 16-17 | 77-82% |
| RNA-seq, childhood Crohn's | 16-32 | 25-27 | 63-86% |
| Microbes, Yachida cohort | 14-15 | 16-17 | 73-78% |
| Microbes, Franzosa cohort | 16-32 | 23-29 | 48-93% |
| Metabolites, Yachida cohort | 29-35 | 29-34 | 77-87% |

The ranges cover five pilots each. Plans are correct on average, but a single small pilot can be well off.

## Coverage of the pilot range

Plans from pilot data report a [range for the uncertainty of the pilot](pilots.md#uncertainty-from-small-pilots). 540 pilots of 10, 20
or 40 participants were drawn from real cohorts, to check how often the range contained the true value in the whole cohort: for power
at three sample sizes each, 1,620 checks in total, and for n once.

| Data | Coverage, power | Pilots | Coverage, n | Pilots |
|---|---:|---:|---:|---:|
| RNA-seq, psoriasis | 91% | 60 | 93% | 60 |
| RNA-seq, childhood Crohn's * | 83% | 80 | 80% | 80 |
| Metabolites, Yachida | 88% | 80 | 99% | 71 |
| Metabolites, Franzosa | 92% | 60 | | 0 |
| Metabolites, two visits (iHMP) * | 76% | 60 | | 0 |
| Microbes, Yachida | 88% | 80 | 85% | 80 |
| Microbes, Franzosa | 84% | 60 | 85% | 60 |
| Microbes, two visits (iHMP) * | 83% | 60 | 78% | 60 |
| **All** | **86%** | **540** | **87%** | **411** |

- **Coverage increases with sample size:** 81% with 8 per group, 85% with 16 and 91% with 32. For 73% of the pilots all three
  ranges contained the true value.
- **Misses are small:** 4 points of power on average. 93% of the true values were inside the range or within 3 points of it.
- **Misses are more often optimistic** (9%) than conservative (5%). This occurs when a few unusual participants matter and the
  pilot includes none of them.
- **Coverage is similar for 10 and 40 participants.** The range is wider for 10: 32 points of power on average, compared with
  18 in the same three datasets.
- **\* These three datasets were not used to choose the method**, so they are the most objective test. Their coverage was lower.
- **The results for n rest on fewer pilots.** In 129 cases even the largest real studies stayed below 80% power, so the n needed
  is unknown. These include some of the most difficult studies, so the coverage for n may be overestimated.
- **For participants outside the pilot**, a stricter test, coverage was 83% for power and 84% for n.

## Pathway analysis

[Pathway analyses](pathways.md) were planned from pilots of two real cohorts and tested on the other patients. In 8 of 150 Reactome
pathways, half of the genes were lowered 1.3-fold. The studies compared 20 with 20 participants:

| Data | Participants in the pilot | Pilots | Predicted power | Observed power | Typical error | Coverage of the range |
|---|---:|---:|---:|---:|---:|---:|
| Psoriasis | 20 | 60 | 73% | 73% | 15 points | 73% |
| Psoriasis | 50 | 60 | 72% | 77% | 13 points | 80% |
| Childhood Crohn's | 20 | 60 | 42% | 34% | 20 points | 82% |
| Childhood Crohn's | 50 | 60 | 38% | 36% | 17 points | 72% |

Plans for pathways are therefore much less precise than for single genes. On average they were close, except in Crohn's with 20
participants, where a few extreme patients matter and small pilots tend to miss them.

## Cross-validated polygenic scores

Studies with independent variants were simulated, and a score was trained and tested by cross-validation in each. The planned
power was compared with the proportion of 1,000 studies in which the score was significant (one-sided, z-score divided by 1.41):

| Phenotype | Participants | Variants | Folds | Planned | Simulated |
|---|---|---|---|---|---|
| Continuous | 4,500 | 50,000 | 5 | 81% | 79% |
| Continuous | 200 | 500 | 2 | 69% | 68% |
| Continuous | 200 | 500 | 5 | 85% | 85% |
| Continuous | 200 | 500 | 10 | 88% | 88% |
| Binary, half cases | 160 | 500 | 5 | 66% | 66% |
| Binary, 30% cases | 300 | 500 | 5 | 75% | 77% |
| Binary, 10% cases | 400 | 500 | 5 | 58% | 58% |

Without an effect, 3% to 6% of studies were significant, close to the intended 5%. With ordinary p-values, it was 9% to 13%.

The simulated scores follow the theory: many independent variants with small effects. Real scores tend to be less accurate, see
[Polygenic scores](scores.md#from-gwas-size-and-heritability). The script is `validation/cross_validation.py`.

## Public data as pilots

[Public studies as pilots](pilots.md#public-data-as-a-pilot) were compared with pilots of 10 participants from the cohort itself, eight
for each study. 5% of 1,000 genes were halved, or 5% of the microbes lowered to a tenth. Participants per group for 80% power:

| Study | n needed | From the public study | From 10 participants of the cohort |
|---|---:|---:|---:|
| Psoriasis, skin | 16 | 18 (13 to 23) | 12 to 17 |
| Lupus, blood | 22 | 19 (16 to 22) | 18 to 25 |
| Healthy teenagers, blood | 10 | **24 (16 to 29)** | 8 to 10 |
| Fatty liver | 9 | **40 (30 to 45)** | 7 to 9 |
| Ulcerative colitis, rectum | 11 | **18 (15 to 22)** | 11 to 13 |
| Liver cancer | 68 | 61 (56 to 69) | 56 to 87 |
| Colon cancer | 40 | 31 (23 to 40) | 30 to 53 |
| Lung cancer | 46 | **37 (35 to 41)** | 32 to 56 |
| Prostate cancer | 31 | **75 (49 to 121)** | 22 to 38 |
| Crohn's, gut microbes | 25 | 31 (17 to 62) | 15 to 41 |
| Healthy, gut microbes | 16 | **12 (11 to 13)** | 12 to 24 |

Brackets show the range reported by the plan. Bold: the range did not contain the n needed. The last column is the lowest and highest
of the eight plans.

[Pathways](pathways.md) showed the same pattern. In eight of these cohorts, 168 pilots of 10 participants gave a typical error of 14
points of power, and the range contained the true value 85% of the time. For the public studies, the typical error was 24 points and
the coverage 30%.

## Effects from discovery studies

In this case the true effects are unknown. Effects discovered in one part of a cohort were tested again in another part.

| Data | Significant features | Sample size | Detected again | Predicted | After `shrink_effects` |
|---|---:|---:|---:|---:|---:|
| Microbes, Yachida | 0-7% | 40 per group | 0% | 41% | **2%** |
| Metabolites, Yachida | 0-6% | 40 per group | 1% | 31% | **5%** |
| RNA-seq, childhood Crohn's | 7-30% | 16 per group | 23% | 44% | **21%** |
| Microbes present or absent, Franzosa | 9-15% | 23 per group | 21% | 40% | **12%** |
| Variants and gene expression | very few | 60 people | 64% | 81% | **59%** |
| Metabolites, Franzosa | 36-42% | 23 per group | 72% | **74%** | 54% |
| Tumour and normal, thyroid | 44-55% | 20 pairs | 75% | **79%** | 64% |
| Microbes, Franzosa | 56-64% | 23 per group | 81% | **79%** | 64% |
| Tumour and normal, kidney | 59-69% | 20 pairs | 76% | **79%** | 70% |
| RNA-seq, psoriasis | 63-70% | 36 per group | 86% | 91% | **83%** |

Bold marks the closer prediction. The number of datasets is small, so
[plan with both](effects.md#reported-and-corrected-effects).

### When correction helps

Real data can't separate the number of effects from their strength, so both were simulated. The table shows the average size of the
reported effects, then of the corrected ones, as a multiple of the true effect. 1 is correct.

| Features with an effect | Low power: 4-25% detected | Medium: 42-77% | High: 97% or more |
|---|---:|---:|---:|
| 1 in 1,000 | 1.60, then 0.70 | 1.36, then 0.92 | 1.02, then 0.92 |
| 1 in 100 | 1.57, then 1.00 | 1.19, then 0.90 | 1.03, then 0.99 |
| 1 in 10 | 2.10, then 1.23 | 1.32, then 0.95 | 1.03, then 0.96 |
| 6 in 10 | 1.67, then 1.13 | 1.15, then 0.93 | 1.03, then 0.94 |

Reported effects are exaggerated by studies with low power, whether effects are rare or common. All effects had the same strength
here. With varying strengths, the corrected effects were closer unless effects were very rare (1 in 1,000).

## False positives

With a target of 5%, the false discovery rate of simulated studies was close to 5%, except with 30% of values below the detection
limit: 6.1%.

For correlations, two real gut cohorts were also used, with microbes and metabolites from different participants, so that every link
found is false. The table shows the proportion of studies that reported one:

| Participants | Yachida: standard p-values | omnipower | Franzosa: standard p-values | omnipower |
|---:|---:|---:|---:|---:|
| 10 | 32% | **8%** | 78% | **0%** |
| 15 | 14% | **5%** | 22% | **5%** |
| 25 | 11% | **4%** | 15% | **5%** |
| 50 | 8% | **4%** | 10% | **5%** |

These microbes have no zeros. In simulated panels of 268 x 266 features with many zeros, standard p-values are unreliable:

| Proportion of zeros | 25 participants: standard p-values | omnipower | 50 participants: standard p-values | omnipower |
|---|---:|---:|---:|---:|
| 20% | 14% | **3%** | 10% | **5%** |
| 40% | 28% | **3%** | 12% | **3%** |
| 50% | 33% | **4%** | 14% | **4%** |
| 80% | 100% | **2%** | 96% | **6%** |

Any repeated value has this effect, not only zero:

| Values | 25 participants: standard p-values | omnipower | 100 participants: standard p-values | omnipower |
|---|---:|---:|---:|---:|
| Binary, 20% yes | 100% | **0%** | 52% | **2%** |
| Binary, 50% yes | 72% | **0%** | 11% | **2%** |
| Absent or present with amounts | 26% | **2%** | 9% | **5%** |
| Loss, normal, gain: 10%, 80%, 10% | 100% | **0%** | 17% | **3%** |
| Loss, normal, gain: 5%, 90%, 5% | 100% | **0%** | 100% | **2%** |

Each value is based on 1,000 studies, so a true 5% can appear as 3.5% to 6.5%.

Every result reports the rate observed in the simulations, with a note if it is clearly too high.

## Comparison with other tools

The table shows the average error of the predicted power in percentage points. Lower is better, and bold is best. Every tool received
the same tables of 20 real participants, the true size of the change, and the proportion of changed features, 5%. The reference is
the power of studies of 8 to 32 other participants per group (or pairs) from the same cohort, analysed with the test that the tool
plans for. Variants were tested separately: no pilot, effects of 0.5 and 0.8 SDs per copy, 50 to 200 participants and a
Bonferroni correction.

| Tool | RNA-seq | Metabolites | Microbes | Metabolites, two visits | Microbes, two visits | Variants |
|---|---:|---:|---:|---:|---:|---:|
| **omnipower** | 5.4 | **5.6** | 7.3 | 3.5 | **6.1** | 1.5 |
| FDRsamplesize2 | 5.2 | 6.3 | 6.8 | 4.2 | 7.5 | |
| ssize.fdr | 5.7 | 6.8 | 7.5 | **3.3** | 8.5 | |
| PROPER | **3.5** | | 20.3 * | | | |
| RnaSeqSampleSize | 8.1 | | 5.6 * | | | |
| MultiPower | 10.9 | 6.3 | **4.9** * | | | |
| RNASeqPower | 12.9 | | 7.8 * | | | |
| ssizeRNA | 12.6 | | 16.9 | | | |
| pwrFDR | 16.0 | 10.4 | 13.0 | 15.4 | 13.0 | |
| pwr | 16.1 | 10.3 | 13.0 | 15.3 | 12.7 | |
| powerEQTL | | | | | | **0.8** |

- **omnipower is comparable to the best general tools.** On the same 40 pilots, the error of `FDRsamplesize2` was 0.2 points higher
  (standard error 0.4) and that of `ssize.fdr` 0.7 points higher (0.5). `powerEQTL` is equally accurate for variants.
- **It is more accurate than tools that plan for one typical feature**, such as `pwr` and `pwrFDR`, by about 8 points, because
  features differ in variability. `pwr` even received the p-value cutoff that gives a false discovery rate of 5%. With a Bonferroni
  cutoff its error was 13 to 33 points.
- **`PROPER` may be slightly more accurate for RNA-seq** analysed with edgeR. With two cohorts the difference, 1.9 points (standard
  error 1.4), is not certain.
- **\* These tools plan for edgeR's exact test.** On microbes this test detected more, but 68% of its findings were false, so
  an accurate prediction of its power is of little use.
- **Much of the error is due to chance in the pilot.** With complete information on a cohort instead of 20 participants, the error
  of omnipower was 1 to 5 points. In the Crohn's RNA-seq data a few unusual samples matter, pilots often miss them, and all
  tools based on t-tests overestimated the power by 3 to 9 points.

Not compared: `powsimR` and `scPower`; SSPA (used by MetaboAnalyst), which also estimates the effects from the pilot; and `MetSizeR`,
which reports no power. There is therefore no comparison for single-cell studies.

### Cross-omics correlation

Proportion of ten real links between gut microbes and metabolites detected in a study of 100 participants:

| Tool | Information provided | Yachida | Franzosa |
|---|---|---:|---:|
| **Observed** | | **74%** | **80%** |
| omnipower | True number of links | 76% | 84% |
| FDRsamplesize2 | True strength of every link | 77% | 82% |
| omnipower | Ten links only | 39% | 46% |
| FDRsamplesize2 | Ten links only | 40% | 49% |
| pwr | One test, Bonferroni | 31% | 38% |

With the same information, omnipower and FDRsamplesize2 were about equally accurate. The assumed number of links matters far more
than the choice of tool.

## Limitations of the validation

- Most known effects were *added* to real data. Real biology may also change the variability of features.
- The checks of correlations used two gut cohorts, and those of single cells only blood.
- Several errors were found and corrected with these same datasets. For those, the results show that the correction works, not that
  it applies to new cohorts.

The scripts are in the [`validation` folder](https://github.com/qwerty239qwe/omnipower/tree/main/validation) of the repository, and the individual comparisons in `validation/results`.
`validation/accuracy.py` produces the summary values and the chart above from them. Two checks were run once and have no script
there: the other tools on correlations, and public studies as pilots, whose results are in the folder.

??? note "Data sources"
    Yachida, Franzosa and iHMP: the curated microbiome-metabolome collection of the Borenstein lab. RNA-seq (SRP035988,
    SRP042228, TCGA KIRC and THCA, GEUVADIS): recount3. Genotypes: 1000 Genomes phase 3. Single cells: GSE96583 and OneK1K.
    The [reference datasets](data.md#public-reference-datasets) of omnipower state theirs in `source`.
