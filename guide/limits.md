# Limits

## Not covered yet

- More than two groups, or more than two visits
- Adjusting for age, sex, batch or the starting value
- Paired studies of yes/no data
- Methylation and copy number
- Relatives and mixed ancestry in genetic studies
- Whether a polygenic score adds to age, sex or family history, and scores of rare variants
- Several cell types at once

If your analysis will adjust for something, you can't plan that part here. Talk to a statistician.

## Where to be careful

**Small pilots.** Plans are right on average, but a single pilot of 10 to 20 people can be well off. With 10 pairs,
predictions were up to 8 points too high on average. The result shows [how far off it could be](pilots.md#how-sure-is-a-small-pilot),
but not for links, yes/no data and `cohens_d`.

**The number of links.** Plans for links depend heavily on `partners` and `partner_fraction`, which nobody knows. Try several.

**Links between features with many zeros.** The more people share the same value, the more false links turn up. This is
the share of studies of 268 x 266 features that reported a link when there was none. It should be 5%:

| Equal values (zeros) per feature | 25 people | 50 people |
|---|---:|---:|
| up to 20% | 5% | 5% |
| 40% | 10% | 6% |
| 50% | 15% | 8% |
| 80% | 100% | 90% |

Leave such features out, or study more people. The result says so in a note when it is clearly too high.

**Links found with other software.** Plans assume the p-values of [`spearman_p`](links.md#test-your-real-data-the-same-way).
With the usual ones, 12% of such studies with 25 people reported something false, even without zeros.

**Polygenic scores from heritability.** The [expected R²](scores.md#from-a-gwas) is a best case. For schizophrenia it was 11%, and 7%
was found. That is the only published score we compared.

**Very low counts and a tiny group.** With averages near 0.4 and 50 against 5 people, 19% of studies reported something false
instead of 5%. The result says so in a note.

**Microbes that many people lack.** Power for extreme changes in them was 8 to 18 points too high in one check.

**Yes/no features** are simulated as independent of each other, even from a pilot.

**A pilot with fewer cells than the study** gives cautious plans.

**Intervals** cover the simulation and the size of the pilot, not doubt about the effect you put in.

## What no sample size fixes

- **Confounding.** If patients are older than controls, more of both won't help.
- **Batch effects.** Don't measure all patients on one day and all controls on another.
- **A wrong effect size.** Plan for the smallest effect that matters, not the one you hope for.
