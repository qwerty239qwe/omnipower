# Reference

```python
import omnipower as op
```

In Python, `help(op.plan_comparison)` shows the same.

## plan_comparison

`op.plan_comparison(data, ...)` plans a study of [two groups](groups.md) or
[before and after](before-after.md). `data` is a layer that describes the controls.

| Option | Default | Meaning |
|---|---|---|
| `cohens_d` | | Difference in means, in SDs. For `Normal` |
| `fold_change` | | 1.5 is 50% higher in cases. For counts and `LogNormal` kinds |
| `odds_ratio` | | For `Binary` |
| `cohens_ds`, `fold_changes`, `odds_ratios` | | The same for named features: `{"IL6": 1.5}`. `{}` means nothing differs |
| `changed_fraction` | 0.05 | Share of the features that differ. Only with one effect for all |
| `gene_sets` | | Test these instead of single features: `{"Pathway": ["TP53", ...]}`. Needs a pilot. See [Pathways](pathways.md) |
| `changed_sets` | | With `gene_sets`: names of those that change. `[]` means none. Left out: `changed_fraction` of them, at random |
| `changed_in_set` | 0.5 | With `gene_sets`: share of the genes in a changed set that change |
| `ratio` | 1 | Controls per case |
| `n_controls` | | Or a fixed number of controls |
| `paired` | `False` | The same people twice, or matched pairs |
| `control_arm` | `False` | With `paired`: compare with controls measured twice too |
| `within_person` | | With `paired`: correlation between a person's two measurements |
| `alpha` | 0.05 | Error rate that the correction controls |
| `correction` | `"bh"` | `"bh"`, `"by"`, `"bonferroni"`, `"holm"`, `None` or a function |
| `dropout` | 0 | Share of people recruited who end up without usable data |
| `test` | | Your own: `f(cases, controls)` returns `{feature: p-value}`, or `{gene set: p-value}` |

Features without names are called F1, F2 and so on.

## plan_correlation

`op.plan_correlation(x, y, ...)` plans a study of [links](links.md) between two layers, or of
[variants](variants.md) and a layer.

| Option | Default | Meaning |
|---|---|---|
| `rho` | | One correlation for every real link |
| `pairs` | | Or named links: `{("IL6", "lactate"): 0.5}`. `{}` means no links |
| `beta` | | With `Genotype`: change per copy, in SDs |
| `betas` | | Or named: `{("rs1", "IL6"): 0.4}` |
| `partner_fraction` | 0.05 | Share of the smaller layer that has partners |
| `partners` | 1 | How many partners each of those has |
| `effect_scale` | | `"underlying"` (before noise) or `"observed"` (as measured) |
| `reliability` | (1, 1) | For x and y: share of the variation that is signal |
| `tested_pairs` | all | With `pairs`: the pairs to test |
| `alpha` | 0.05 | Error rate that the correction controls |
| `correction` | `"bh"` | As above |
| `dropout` | 0 | Share of people without both measurements |
| `test` | | Your own: `f(x, y, pairs)` returns `{pair: p-value}` |

Features without names are called X1, X2 and so on, and Y1, Y2 and so on.

## Study

Both functions return a `Study` with four methods.

| Method | Returns |
|---|---|
| `estimate_sample_size(power=0.8, cutoff=None, max_n=10000)` | A `Result` with the smallest n found |
| `estimate_power(n, cutoffs=None)` | A `Result` |
| `estimate_power_curve(n, cutoffs=None)` | A `PowerCurve`; `n` is a list |
| `estimate_detectable_effect(n, power=0.8, direction="up")` | A `Result` with the weakest effect found. `"down"` looks for decreases |

All of them also take `method="simulation"` or `"formula"`, `simulations=1000` and `seed=0`. `cutoffs` count every real
link of at least that strength, for example `[0.3, 0.5]`.

## Result

| Field | Meaning |
|---|---|
| `power` | Share of the real effects found |
| `n`, `n_controls`, `n_total` | People with usable data. `n` counts cases, pairs or people with both measurements |
| `n_recruited` | People to recruit, with dropout |
| `effect`, `effect_name` | The effect, and what it is |
| `power_range` | What the power could be, given [how small the pilot is](pilots.md#how-sure-is-a-small-pilot). For groups and pairs planned from a pilot |
| `n_range` | The same for the n of `estimate_sample_size`. `None` at the end means that no size up to `max_n` is enough |
| `fdr`, `fdr_ci` | Share of findings that are false, and its 95% interval |
| `fwer` | Chance of any false finding |
| `p_any_rejection` | Chance of any finding |
| `family_size` | Number of tests |
| `at(cutoff)`, `by_cutoff` | `power`, `power_ci`, `p_any_target` and `n_targets` for one cutoff, or all |
| `notes`, `unavailable` | Things to know, and why a field is `None` |
| `tried`, `crossing`, `confirmed` | How the sample size search went. Sizes with clearly too little or too much power got fewer simulations |
| `seed` | The random seed |
| `to_dict(replicates=False)` | All of it and the design, for `json.dump` |

`PowerCurve` has `results`, `rows()` for a table, and `first_crossing(power=0.8)`.

## Layers

| Layer | For |
|---|---|
| `Normal(mean=0, sd=1)` | Bell-shaped values, logs, scores |
| `LogNormal(cv, missing=0)` | Positive, skewed values |
| `Metabolomics(cv, missing=0)`, `Proteomics(cv, missing=0)` | The same, for these data |
| `Counts(mean, dispersion)`, `RNASeq(mean, dispersion)` | Read counts |
| `Microbiome(mean, log_sd, absent=0, compositional=False)` | Reads per microbe |
| `SingleCell(mean, dispersion, cells, cell_dispersion=0.5)` | One cell type, added up per donor |
| `Binary(p)` | Yes or no |
| `Genotype(maf)` | 0, 1 or 2 copies |

All take `features`, a number or a list of names. `missing` and `absent` are explained in
[Missing values and microbes](assays.md).

Every layer can come from a pilot instead: `from_pilot(table, ...)`.

| Layer | Options of `from_pilot` |
|---|---|
| `Normal` | `groups`, `person` |
| `LogNormal`, `Metabolomics`, `Proteomics` | `groups`, `person`, `control` |
| `Counts`, `RNASeq` | `groups`, `depth`, `control`, `person` |
| `Microbiome` | The same and `compositional` |
| `SingleCell` | `donor`, `groups`, `depth`, `control`, `cells`, `features` |
| `Binary` | `groups`, `control` |
| `Genotype` | None |

## plan_score

`op.plan_score(score, ...)` plans a study that tests a [polygenic score](scores.md). For a disease it takes the options of
`plan_comparison` that fit, such as `ratio`; for a trait `alpha` and `dropout`. It returns a `Study`.

`op.PolygenicScore(...)` describes the score, in one of these ways:

| Option | Meaning |
|---|---|
| `r2` | Share of the trait it explains |
| `heritability` and `gwas_n` | Work that out from the GWAS. `gwas_n` is `(cases, controls)` for a disease |
| `odds_ratio` | For a disease, per SD of the score |
| `odds_ratios` or `betas`, with `maf` | Per copy of each variant: `{"rs1": 1.2}` and `{"rs1": 0.3}` |

| Further option | Default | Meaning |
|---|---|---|
| `prevalence` | | For a disease, with `r2` or `heritability`: share of people who get it |
| `variants` | 60,000 | With `heritability`: independent variants in the genome |
| `portability` | 1 | Share of the R² that is left in people of your study's ancestry |

`score.estimate_gwas_size(r2=...)` gives the GWAS needed for a score that good.

## spearman_test

`op.spearman_test(x, y)` correlates every feature of `x` with every feature of `y`, two tables of the same people. It returns
Spearman's `rho` and two-sided p-values, both as tables. Plans use the same p-values. See
[Test your real data the same way](links.md#test-your-real-data-the-same-way).

`op.spearman_p(rho, n)` does it from correlations between `n` people, at least 10. It can't allow for zeros.

## shrink_effects

`op.shrink_effects(p_values=..., cutoff=..., fold_changes=...)` corrects effects that were picked for being
significant. Give the effect under the name that the plan uses, and get the same back. See
[Choose an effect](effects.md#dont-copy-effects-from-a-paper-as-they-are).
