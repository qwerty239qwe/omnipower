# Accuracy

We treated real data sets as the whole population, drew small studies from them, and compared what those found with what
omnipower had predicted.

![Predicted power against the share really found. Most points lie close to the diagonal; five discoveries lie far below it.](img/accuracy.svg)

- **When the true effect is known, predictions are close.** Over 98 comparisons they were off by 3.1 points on average. 80%
  were within 5 points and 97% within 10. The worst was 19 points.
- **When the effect comes from a study that discovered it, plans can be far too hopeful**, by about 40 points at worst.
- **One small pilot can be well off.** The range that a plan shows for it held the truth in 86% of our checks.
- **The formulas agree with R's `pwr`** wherever the two do the same thing.

Half of the 98 are single-cell studies, and the other half were off by 3.7 points. By type of study:

| Study | Comparisons | Off by, on average | Within 10 points | Worst |
|---|---:|---:|---:|---:|
| Two groups | 16 | 2.3 | 100% | 7 |
| Before and after | 8 | 4.9 | 100% | 8 |
| Links between omics | 8 | 3.1 | 100% | 5 |
| Genetic variants | 6 | 1.5 | 100% | 3 |
| Single cells | 48 | 2.4 | 98% | 11 |
| Missing values and microbes | 12 | 6.4 | 83% | 19 |

Many share a cohort, so read this as a description, not a guarantee. Plans that we misinformed on purpose, to see what that
costs, are not counted.

## Does the plan give 80%?

Plans from pilots of 20 people, tried on *other* people from the same cohort. 5% of the features were changed by a known
amount.

| Data | Planned per group | Really needed | Found with the plan |
|---|---:|---:|---:|
| RNA-seq, psoriasis | 15-17 | 16-17 | 77-82% |
| RNA-seq, childhood Crohn's | 16-32 | 25-27 | 63-86% |
| Microbes, Yachida cohort | 14-15 | 16-17 | 73-78% |
| Microbes, Franzosa cohort | 16-32 | 23-29 | 48-93% |
| Metabolites, Yachida cohort | 29-35 | 29-34 | 77-87% |

The ranges are over five pilots each. They show that plans are right on average, but that one small pilot is a gamble.

## Is the range for a small pilot right?

Plans from a pilot show [what the pilot leaves open](pilots.md#how-sure-is-a-small-pilot). We drew 540 pilots of 10, 20 or 40
people from real cohorts, and checked how often the truth in the whole cohort was inside: for power at three study sizes each,
so 1,620 checks, and for n once.

| Data | Power: truth inside | Pilots | n: truth inside | Pilots |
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

- **Larger studies are easier:** 81% of the truths were inside with 8 per group, 85% with 16 and 91% with 32. For 73% of the
  pilots all three were.
- **When it misses, it misses by little:** by 4 points of power on average. 93% of the truths were inside or within 3 points.
- **Misses are more often too hopeful** (9%) than too cautious (5%). That happens when a few unusual people matter and the pilot
  has none of them.
- **It works about as well with 10 people as with 40.** The range is just wider: 32 points
  of power on average, against 18 in the same three data sets.
- **\* These three played no part in choosing the method**, so they are the fairest test, and they did worse than the others.
- **The n column rests on fewer pilots.** In 129 cases even the largest real studies stayed below 80%, so nobody knows the n
  really needed. Those are some of the hardest studies, which may flatter that column.
- **Among people who were not in the pilot**, a harder test, the truth was inside 83% of the time for power and 84% for n.

## Pathways

We planned [pathway analyses](pathways.md) from pilots of two real cohorts, then ran them on the other patients. In 8 of 150
Reactome pathways, half of the genes were lowered 1.3-fold. Studies had 20 against 20 people:

| Data | People in the pilot | Pilots | Planned | Real | Typically off by | Truth inside the range |
|---|---:|---:|---:|---:|---:|---:|
| Psoriasis | 20 | 60 | 73% | 73% | 15 points | 73% |
| Psoriasis | 50 | 60 | 72% | 77% | 13 points | 80% |
| Childhood Crohn's | 20 | 60 | 42% | 34% | 20 points | 82% |
| Childhood Crohn's | 50 | 60 | 38% | 36% | 17 points | 72% |

So plans for pathways are much rougher than for single genes. On average they were close, except in Crohn's with 20 people, where
a few extreme patients matter and small pilots tend to miss them.

## Public studies as pilots

[Can a public study be the pilot?](pilots.md#can-a-public-study-be-the-pilot) We compared one with pilots of 10 people from the
cohort itself, eight for each study. 5% of 1,000 genes were halved, or 5% of the microbes lowered to a tenth. People per group
for 80% power:

| Study | Really needed | From the public study | From 10 of its own people |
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

In brackets: the range that the plan showed. Bold: it missed the truth. The last column is the lowest and highest of the eight
plans.

[Pathways](pathways.md) had the same problem. In eight of these cohorts, 168 pilots of 10 people gave a power that was typically
14 points off, with the truth inside the range 85% of the time. The public studies were 24 points off, and their range held it 30% of the time.

## Effects from discoveries

Here nobody knows the truth. We took the effects that one part of a cohort discovered, and looked for them again in another
part.

| Data | Share significant | Size | Found again | Predicted | After `shrink_effects` |
|---|---:|---:|---:|---:|---:|
| Microbes, Yachida | 0-7% | 40 per group | 0% | 41% | **2%** |
| Metabolites, Yachida | 0-6% | 40 per group | 1% | 31% | **5%** |
| RNA-seq, childhood Crohn's | 7-30% | 16 per group | 23% | 44% | **21%** |
| Microbes carried or not, Franzosa | 9-15% | 23 per group | 21% | 40% | **12%** |
| Variants and gene expression | very few | 60 people | 64% | 81% | **59%** |
| Metabolites, Franzosa | 36-42% | 23 per group | 72% | **74%** | 54% |
| Tumour and normal, thyroid | 44-55% | 20 pairs | 75% | **79%** | 64% |
| Microbes, Franzosa | 56-64% | 23 per group | 81% | **79%** | 64% |
| Tumour and normal, kidney | 59-69% | 20 pairs | 76% | **79%** | 70% |
| RNA-seq, psoriasis | 63-70% | 36 per group | 86% | 91% | **83%** |

Bold is the closer one. These are few data sets, so [plan with both](effects.md#plan-with-both).

### When shrinking helps

Real data can't separate how many effects there are from how strong they are, so we simulated both. The table shows how
large the reported effects were on average, then the corrected ones, as a multiple of the truth. 1 is right.

| Features with an effect | Weak study: found 4-25% of them | Middling: 42-77% | Strong: 97% or more |
|---|---:|---:|---:|
| 1 in 1,000 | 1.60, then 0.70 | 1.36, then 0.92 | 1.02, then 0.92 |
| 1 in 100 | 1.57, then 1.00 | 1.19, then 0.90 | 1.03, then 0.99 |
| 1 in 10 | 2.10, then 1.23 | 1.32, then 0.95 | 1.03, then 0.96 |
| 6 in 10 | 1.67, then 1.13 | 1.15, then 0.93 | 1.03, then 0.94 |

Read across, not down: a weak study exaggerates, whether effects are rare or common. All effects had the same strength here.
When they varied, the corrected ones were closer unless effects
were very rare (1 in 1,000).

## False findings

At a limit of 5%, simulated studies stayed close to it, except with 30% of values too low to detect: 6.1%.

For links we also used two real gut cohorts, with microbes and metabolites from different people, so that every link found is
false. This is the share of studies that reported one:

| People | Yachida: usual p-values | omnipower | Franzosa: usual p-values | omnipower |
|---:|---:|---:|---:|---:|
| 10 | 32% | **8%** | 78% | **0%** |
| 15 | 14% | **5%** | 22% | **5%** |
| 25 | 11% | **4%** | 15% | **5%** |
| 50 | 8% | **4%** | 10% | **5%** |

These microbes have no zeros. In simulated panels of 268 x 266 features with many, the usual p-values fail badly:

| Values that are zero | 25 people: usual p-values | omnipower | 50 people: usual p-values | omnipower |
|---|---:|---:|---:|---:|
| 20% | 14% | **3%** | 10% | **5%** |
| 40% | 28% | **3%** | 12% | **3%** |
| 50% | 33% | **4%** | 14% | **4%** |
| 80% | 100% | **2%** | 96% | **6%** |

Any repeated value has this effect, not only zero:

| Values | 25 people: usual p-values | omnipower | 100 people: usual p-values | omnipower |
|---|---:|---:|---:|---:|
| Yes or no, 20% yes | 100% | **0%** | 52% | **2%** |
| Yes or no, 50% yes | 72% | **0%** | 11% | **2%** |
| Yes or no with amounts | 26% | **2%** | 9% | **5%** |
| Loss, normal, gain: 10%, 80%, 10% | 100% | **0%** | 17% | **3%** |
| Loss, normal, gain: 5%, 90%, 5% | 100% | **0%** | 100% | **2%** |

Each number rests on 1,000 studies, so 5% can come out as 3.5% to 6.5%.

The result shows the rate it sees, and a note warns you when it is clearly too high.

## Compared with other tools

Each number is how many points of power a prediction was off, on average. Lower is better, bold is best. Every tool got the
same tables of 20 real people, the true size of the change, and that 5% of the features change. The truth is what studies of
8 to 32 other people per group (or pairs) from the same cohort found, analysed with the test that the tool plans for. Variants
were checked apart: no pilot, effects of 0.5 and 0.8 SDs per copy, 50 to 200 people and a Bonferroni correction.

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

- **omnipower ties with the best general tools.** On the same 40 pilots, `FDRsamplesize2` was off by 0.2 points more (standard
  error 0.4) and `ssize.fdr` by 0.7 more (0.5). `powerEQTL` is as good for variants.
- **It beats tools that plan for one typical feature**, such as `pwr` and `pwrFDR`, by about 8 points. Features differ too much
  for that. `pwr` was even told the p-value cutoff that gives a false discovery rate of 5%; with a Bonferroni cutoff it was
  off by 13 to 33.
- **`PROPER` may be a little better for RNA-seq** if you analyse with edgeR. With two cohorts the difference, 1.9 points
  (standard error 1.4), is not certain.
- **\* These plan for edgeR's exact test.** On microbes that test found more, but 68% of its findings were false. Predicting it
  well is of little use.
- **Much of the error is the luck of the pilot.** Told everything about a cohort instead of 20 people, omnipower was off by 1 to 5
  points. In the Crohn's RNA-seq a few unusual samples matter a lot, pilots often miss them, and every tool based
  on t-tests was 3 to 9 points too hopeful.

Not compared: `powsimR` and `scPower`, SSPA (used by MetaboAnalyst), which learns the effects from the pilot too, and `MetSizeR`,
which gives no power. So nothing here says how omnipower compares for single cells.

### Links

How many of ten real links between gut microbes and metabolites does a study of 100 people find?

| Tool | What it was told | Yachida | Franzosa |
|---|---|---:|---:|
| **Really found** | | **74%** | **80%** |
| omnipower | True number of links | 76% | 84% |
| FDRsamplesize2 | True strength of every link | 77% | 82% |
| omnipower | Ten links only | 39% | 46% |
| FDRsamplesize2 | Ten links only | 40% | 49% |
| pwr | One test, Bonferroni | 31% | 38% |

Given the same information, omnipower and FDRsamplesize2 were about equally good. The number of links you assume matters far
more than the tool.

## How far to trust this

- Most known effects were *added* to real data. Real biology may also change how much features vary.
- The checks on links used two gut cohorts, and those on single cells only blood.
- Several faults were found and fixed with these same data sets. For those, the results show that the fix works, not that
  it holds for new cohorts.

The scripts are in the `validation` folder of the repository, with the single comparisons in `validation/results`. Two checks were
one-offs without a script there: the other tools on links, and public studies as pilots, whose results are in the folder.
`validation/accuracy.py` turns those into the numbers and the chart at the top.

??? note "Where the data come from"
    Yachida, Franzosa and iHMP: the curated microbiome-metabolome collection of the Borenstein lab. RNA-seq (SRP035988,
    SRP042228, TCGA KIRC and THCA, GEUVADIS): recount3. Genotypes: 1000 Genomes phase 3. Single cells: GSE96583 and OneK1K.
    The [studies that come with omnipower](data.md#from-a-public-study-if-you-have-no-data-yet) name theirs in `source`.
