# Polygenic scores

A polygenic score (PGS or PRS) combines many variants into one number per person. omnipower estimates:

- the sample size needed to show that a score predicts a trait or disease
- the size of the GWAS needed to build a score

The accuracy of the score can be specified in several ways. They depend on the phenotype:

- A **trait** is a continuous phenotype, such as height or blood pressure.
- A **disease** is any binary phenotype, including a continuous measurement that was binarized with a cutoff.

## Known R² or odds ratio

```python
import omnipower as op

trait = op.PolygenicScore(r2=0.05)               # continuous: explains 5% of a trait
disease = op.PolygenicScore(odds_ratio=1.5)      # binary: odds of the disease, per SD of the score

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

Publications on polygenic scores report one of these. A trait is tested by linear regression, a disease by comparing the scores of
cases and controls. For two controls per case, use `plan_score(disease, ratio=2)`.

## From GWAS size and heritability

If no score exists yet, its expected accuracy follows from the size of the GWAS and the heritability of the trait:

```python
score = op.PolygenicScore(heritability=0.3, gwas_n=100_000)      # continuous phenotype, no prevalence
print(f"{score.r2:.1%}")
print(op.plan_score(score).estimate_sample_size(method="formula").n)
```

```text
10.0%
76
```

Use the SNP heritability, which many GWAS report from LDSC. For a disease, specify cases and controls separately, and the
prevalence:

```python
disease = op.PolygenicScore(heritability=0.24, gwas_n=(53_386, 77_258), prevalence=0.01)     # binary phenotype
print(f"{disease.r2:.1%}")
```

```text
11.5%
```

!!! warning "The expected R² is a best case"
    These are the values of a real schizophrenia GWAS. The expected R² is 11.5%, and the published score explained 7.3%
    ([Trubetskoy and others, 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9392466/)). Therefore also plan with half the R²:
    `op.PolygenicScore(r2=0.057, prevalence=0.01)`.

### Continuous or binarized phenotype

`prevalence` applies only to binary phenotypes. For a continuous phenotype, omit it. If a continuous measurement is
binarized, `prevalence` is the proportion of the population beyond the cutoff. The same GWAS and study, with the measurement
kept continuous and with the highest 30% defined as cases:

```python
continuous = op.PolygenicScore(heritability=0.3, gwas_n=100_000)
binarized = op.PolygenicScore(heritability=0.3, gwas_n=(30_000, 70_000), prevalence=0.3)

print(op.plan_score(continuous).estimate_sample_size(method="formula").n_total)
print(op.plan_score(binarized, ratio=70 / 30).estimate_sample_size(method="formula").n_total)
```

```text
76
200
```

Binarizing discards information, so analyse the continuous values if they are available.

With `prevalence`, the heritability must be on the **liability scale**. For a binarized measurement that is approximately normally
distributed, this is the heritability of the original measurement.

## Required GWAS size

For a score that explains 10% of a trait with a heritability of 30%:

```python
print(op.PolygenicScore(heritability=0.3).estimate_gwas_size(r2=0.10))
```

```text
100000
```

## From summary statistics

For a score with few variants, specify their odds ratios, or `betas` for a trait, and their allele frequencies:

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

The second plan is larger because variants selected for significance [appear stronger than they are](effects.md#published-effect-sizes).

- List **one variant per block** in linkage disequilibrium, for example after clumping.
- `odds_ratios` are per copy of the allele, and `maf` must be the frequency of the same allele, even if it is above 0.5. For
  `betas` either allele is valid.
- The plan simulates whole copies of each variant. With a few rare variants, most people have the same score, and cases and controls
  differ in spread. A normal distribution would give wrong plans here.
- omnipower does not read complete summary statistics files or estimate heritability. Use LDSC for this.

## Notes

- **Independent participants.** If the participants were also in the GWAS, the score appears far better than it is.
- **Other ancestries:** scores lose much of their R². If half remains, use `portability=0.5`.
- **Age, sex and family history** are not included. The plan tests whether the score predicts at all, not whether it adds to them.
- **Whole genomes:** heritability and `variants=60_000` refer to common variants. The contribution of rare variants is not covered,
  unless they are listed individually as above. omnipower then draws the 50 strongest variants individually, and the others from a
  normal distribution.
- **One score and many proteins:** use `plan_correlation(score, proteins, rho=0.2)`.
