# Limitations

## Not supported

- More than two groups, or more than two visits
- Adjustment for age, sex, batch or baseline values
- Paired binary data
- Methylation and copy number
- Relatives and mixed ancestry in genetic studies
- The added value of a polygenic score beyond age, sex or family history
- The contribution of rare variants to a score planned from heritability. Variants of any frequency can be
  [listed individually](scores.md#from-summary-statistics)
- Several cell types at once

Adjusted analyses can't be planned with omnipower. Consult a statistician for these.

## Known limitations

### Pilot data

- **Small pilots.** Plans are correct on average, but a single pilot of 10 to 20 participants can be well off. With 10 pairs,
  predictions were up to 8 percentage points too high on average. The result shows
  [the possible error](pilots.md#uncertainty-from-small-pilots), except for correlations and binary data, and for `cohens_d` unless
  the plan is for pathways or the pilot consists of pairs.
- **Public data as a pilot.** Plans from another lab's study were typically off by a
  [factor of 1.6](pilots.md#public-data-as-a-pilot), which the range does not show. Ten participants of your own are
  more reliable.
- **Pathways.** A single plan was typically [13 to 20 percentage points off](accuracy.md#pathway-analysis), even with 50
  participants in the pilot. Consider the range, not only the estimate.
- **Fewer cells in the pilot than in the study** give conservative plans.

### Correlations

- **Number of links.** Plans depend strongly on `partners` and `partner_fraction`, which are not known in advance. Compare several
  values.
- **Other software.** Plans assume the p-values of [`spearman_test`](links.md#analysis-of-the-collected-data). With standard
  p-values, 11% of studies with 25 participants and very large panels report a link when none exists, and nearly all of them when
  most values are zero.
- **Many zeros.** Links between such features are hard to detect. With 25 participants of whom only 4 have each feature, even a
  perfect match is not significant in a panel of 268 x 266.
- **Rare counts.** Correlations between features with few reads are underestimated from a pilot.

### Counts and microbiome data

- **Very low counts and a very small group.** With averages near 0.4 and 50 against 5 participants, 19% of studies reported a false
  finding instead of 5%. A note in the result states this.
- **Microbes absent in many participants.** Power for extreme changes was 8 to 18 percentage points too high in one check.
- **`Counts` for microbes.** Use `Microbiome` instead: the distribution of `Counts` has far more values near zero than real
  microbes, and overestimates the sample size.
- **Compositional data.** `compositional` covers how real changes lower the proportions of the other microbes, not the correlations
  that proportions alone induce between them.
- **Sequencing depth.** All simulated samples have the same depth.

### Other

- **Polygenic scores from heritability.** The [expected R²](scores.md#from-gwas-size-and-heritability) is a best case. For
  schizophrenia it was 11%, and 7% was observed. This is the only published score that was compared.
- **Binary data** are simulated as independent features, even from a pilot, and the proportions in a pilot are assumed to be exact.
- **Intervals** cover the simulation and the size of the pilot, not uncertainty in the effect size.

## Design problems that sample size does not solve

- **Confounding.** If patients are older than controls, a larger sample does not remove the bias.
- **Batch effects.** Do not measure all patients on one day and all controls on another.
- **Unrealistic effect sizes.** Plan for the smallest relevant effect, not the most optimistic one.
