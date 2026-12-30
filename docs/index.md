# omnipower

Sample size and power estimation for omics studies, by simulation or formula.

[Getting started](first-plan.md){ .md-button .md-button--primary }
[Validation](accuracy.md){ .md-button }

## Example

How many participants does a study need to find proteins that differ 1.5-fold between patients and controls?

```python
import omnipower as op

proteins = op.Proteomics.from_reference("Bader2020")
study = op.plan_comparison(proteins, fold_change=1.5, changed_fraction=0.1)
result = study.estimate_sample_size(power=0.8)
print(result.n, "cases and", result.n_controls, "controls")
```

```text
33 cases and 33 controls
```

The variability of the 856 proteins comes from Bader2020, one of 31 public datasets included in the package. 10% of the proteins
are assumed to differ, and 80% of those are expected to be detected. `result.summarize()` lists all assumptions and their sources.

The required number depends strongly on the size of the difference:

![Power against participants per group for three effects in 856 proteins. For 80% power, a 2-fold change requires 12 participants per group, 1.5-fold 33 and 1.3-fold 77.](img/protein-power.svg)

In tests on real data, predicted power was off by 3.1 percentage points on average for known effects, over 98 comparisons. See
[Validation](accuracy.md).

## Workflow

```mermaid
flowchart TB
    data{{"<b>1. Available data</b>"}}
    data --> pilot["<b>Pilot or similar table</b><br><code>from_pilot(table)</code>"]
    data --> paper["<b>Published mean and SD</b><br><code>cv = SD / mean</code>"]
    data --> public["<b>No data yet</b><br><code>from_reference(name)</code>"]

    pilot & paper & public --> design{{"<b>2. Study design</b>"}}
    design --> groups["<b>Groups or paired samples</b><br><code>plan_comparison()</code>"]
    design --> links["<b>Correlation or association</b><br><code>plan_correlation()</code>"]

    groups & links --> effect{{"<b>3. Effect size</b>"}}
    effect --> relevant["<b>Smallest relevant effect</b><br><code>fold_change or rho</code>"]
    effect --> published["<b>Published effect</b><br><code>shrink_effects()</code>"]
    effect --> unknown["<b>Unknown</b><br>omit it"]

    relevant & published --> answer{{"<b>4. Estimate</b>"}}
    answer --> size["<b>Sample size</b><br><code>estimate_sample_size()</code>"]
    answer --> power["<b>Power</b><br><code>estimate_power()</code>"]
    unknown --> detectable["<b>Smallest detectable effect</b><br><code>estimate_detectable_effect()</code>"]

    click pilot "pilots/"
    click paper "data/#published-summary-statistics"
    click public "data/#public-reference-datasets"
    click groups "groups/"
    click links "links/"
    click relevant "effects/"
    click published "effects/#published-effect-sizes"
    click unknown "first-plan/#available-estimates"
    click size "results/"
    click power "results/"
    click detectable "first-plan/#available-estimates"
```

Each box links to its page. In the example above, `from_reference("Bader2020")` is step 1, `plan_comparison` step 2,
`fold_change=1.5` step 3 and `estimate_sample_size` step 4.

For a polygenic score, `plan_score` replaces steps 1 to 3. See [Polygenic scores](scores.md).

## Study designs

| Question | Example | Guide |
|---|---|---|
| Differences between patients and controls | Genes in psoriatic and healthy skin | [Two-group comparison](groups.md) |
| Changes within the same participants | Metabolites before and after a diet | [Paired designs](before-after.md) |
| Differences between pathways | Interferon genes in patients and controls | [Pathway analysis](pathways.md) |
| Correlations between two omics layers | Gut microbes and blood metabolites | [Cross-omics correlation](links.md) |
| Effects of variants on a molecule | Variants and protein levels | [Genetic association](variants.md) |
| Prediction of a trait by a polygenic score | A score for LDL in a new cohort | [Polygenic scores](scores.md) |
| Differences within one cell type | B cells of patients and controls | [Single-cell RNA-seq](single-cells.md) |

All designs share the same interface.

## Supported data

Bulk and single-cell RNA-seq, microbiome, metabolomics, proteomics, genotypes, binary data such as mutation status, and
approximately normal measurements. Input values can come from [pilot data](pilots.md), public datasets or publications.

!!! note "Early release"
    This is version 0.1. Review the [limitations](limits.md) before using it for a grant or ethics application.
