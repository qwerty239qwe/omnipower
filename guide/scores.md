# Polygenic scores

A polygenic score (PGS or PRS) sums up many variants into one number per person. This page is for two questions:

- How many people do I need to show that a score predicts a trait or disease?
- How large must the GWAS behind the score be?

Say how good the score is in the way that you know it.

## You know R² or the odds ratio

```python
import omnipower as op

trait = op.PolygenicScore(r2=0.05)               # explains 5% of a trait
disease = op.PolygenicScore(odds_ratio=1.5)      # odds of the disease, per SD of the score

for score in (trait, disease):
    print(op.plan_score(score).estimate_sample_size(method="formula"))
```

```text
n = 154 with both measurements
  effect: rho = 0.224
  power: 80.1%, 1 link(s)
  1 test(s), correction: bh, alpha 0.05; assumes no assay noise
  method: formula
n = 97 cases and 97 controls
  effect: cohens d = 0.405
  power: 80.2%, 1 changed feature(s)
  1 test(s), correction: bh, alpha 0.05; t-test
  method: formula
```

Papers on scores report one of these. A trait is tested by linear regression, a disease by comparing the scores of cases and
controls. For two controls per case, use `plan_score(disease, ratio=2)`.

## From a GWAS

No score yet, but another cohort's GWAS? Its size and the heritability of the trait say how good a score could be:

```python
score = op.PolygenicScore(heritability=0.3, gwas_n=100_000)
print(f"{score.r2:.1%}")
print(op.plan_score(score).estimate_sample_size(method="formula").n)
```

```text
10.0%
76
```

Use the SNP heritability, which many GWAS report from LDSC. For a disease, give cases and controls apart, and say how
common it is:

```python
disease = op.PolygenicScore(heritability=0.24, gwas_n=(53_386, 77_258), prevalence=0.01)
print(f"{disease.r2:.1%}")
```

```text
11.5%
```

!!! warning "This is a best case"
    These are the numbers of a real schizophrenia GWAS. Theory expects 11.5%, and the published score explained 7.3%
    ([Trubetskoy and others, 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9392466/)). So plan with
    half the R² as well: `op.PolygenicScore(r2=0.057, prevalence=0.01)`.

## How large a GWAS?

For a score that explains 10% of a trait with a heritability of 30%:

```python
print(op.PolygenicScore(heritability=0.3).estimate_gwas_size(r2=0.10))
```

```text
100000
```

## From summary statistics

If the score has few variants, list them with their odds ratios, or `betas` for a trait, and how common they are:

```python
odds_ratios = {"rs1": 1.25, "rs2": 1.15, "rs3": 0.80}
maf = {"rs1": 0.30, "rs2": 0.45, "rs3": 0.12}

reported = op.PolygenicScore(odds_ratios=odds_ratios, maf=maf)
print(op.plan_score(reported).estimate_sample_size(method="formula").n)

corrected = op.shrink_effects(odds_ratios=odds_ratios, cutoff=5e-8,
                              p_values={"rs1": 1e-20, "rs2": 1e-9, "rs3": 3e-8})
corrected = op.PolygenicScore(odds_ratios=corrected, maf=maf)
print(op.plan_score(corrected).estimate_sample_size(method="formula").n)
```

```text
383
551
```

The second plan is larger because variants picked for being significant [look stronger than they are](effects.md#dont-copy-effects-from-a-paper-as-they-are).

- List **one variant per block** of variants inherited together, for example after clumping.
- `odds_ratios` are per copy of the allele, and `maf` must be the frequency of that same allele, even if it is above 0.5. For
  `betas` either allele will do.
- The plan counts whole copies of each variant. With a few rare ones, most people have the same score, and cases and controls
  differ in spread. A bell curve would get such plans wrong.
- omnipower doesn't read whole summary statistics files or estimate heritability. LDSC does that.

## Good to know

- **The people must be new.** If they were also in the GWAS, the score looks far better than it is.
- **Another ancestry:** scores lose much of their R² there. If half is left, use `portability=0.5`.
- **Age, sex and family history** are not in the plan. It asks whether the score predicts at all, not whether it adds to them.
- **Whole genomes:** heritability and `variants=60_000` are about common variants. What rare ones add is not covered, unless you
  list them yourself as above. omnipower then draws the 50 strongest variants one by one, and the others as a bell curve.
- **One score, many proteins?** Use `plan_correlation(score, proteins, rho=0.2)`.
