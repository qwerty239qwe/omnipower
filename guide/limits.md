# Limits

## Not covered yet

- More than two groups, or more than two visits
- Adjusting for age, sex, batch or the starting value
- Paired studies of yes/no data
- Methylation and copy number
- Relatives and mixed ancestry in genetic studies
- Whether a polygenic score adds to age, sex or family history
- What rare variants add to a score planned from heritability. You can [list variants](scores.md#from-summary-statistics) of any
  frequency yourself
- Several cell types at once

If your analysis will adjust for something, you can't plan that part here. Talk to a statistician.

## Where to be careful

**Small pilots.** Plans are right on average, but a single pilot of 10 to 20 people can be well off. With 10 pairs,
predictions were up to 8 points too high on average. The result shows [how far off it could be](pilots.md#how-sure-is-a-small-pilot),
but not for links and yes/no data, nor for `cohens_d` unless you plan pathways or have a pilot of pairs.

**Pathways.** A single plan was typically [13 to 20 points off](accuracy.md#pathways), even with 50 people in the pilot. Read the
range, not just the number.

**Public data as a pilot.** Plans from another lab's study were typically off by a
[factor of 1.6](pilots.md#can-a-public-study-be-the-pilot), and the range doesn't show it. Ten people of your own do better.

**The number of links.** Plans for links depend heavily on `partners` and `partner_fraction`, which nobody knows. Try several.

**Links found with other software.** Plans assume the p-values of [`spearman_test`](links.md#test-your-real-data-the-same-way).
With the usual ones, 11% of studies with 25 people and very large panels report a link when there is none, and nearly all of
them when most values are zero.

**Links between features with many zeros** are hard to find. With 25 people of whom only 4 have each feature, even a
perfect match is not rare enough for a panel of 268 x 266.

**Polygenic scores from heritability.** The [expected R²](scores.md#from-a-gwas) is a best case. For schizophrenia it was 11%, and 7%
was found. That is the only published score we compared.

**Very low counts and a tiny group.** With averages near 0.4 and 50 against 5 people, 19% of studies reported something false
instead of 5%. The result says so in a note.

**Microbes that many people lack.** Power for extreme changes in them was 8 to 18 points too high in one check.

**General counts for microbes.** Use `Microbiome`, not `Counts`: the shape of `Counts` has far more values near zero than real
microbes, and asks for too many people.

**Shares of a total.** `compositional` covers how real changes push the other microbes down, not the correlations that shares
alone cause between them.

**Links between rare counts.** Learned from a pilot, correlations between features with few reads come out too weak.

**Sequencing depth.** Every simulated sample has the same.

**Yes/no features** are simulated as independent of each other, even from a pilot, and a pilot's share of yes is taken at face
value.

**A pilot with fewer cells than the study** gives cautious plans.

**Intervals** cover the simulation and the size of the pilot, not doubt about the effect you put in.

## What no sample size fixes

- **Confounding.** If patients are older than controls, more of both won't help.
- **Batch effects.** Don't measure all patients on one day and all controls on another.
- **A wrong effect size.** Plan for the smallest effect that matters, not the one you hope for.
