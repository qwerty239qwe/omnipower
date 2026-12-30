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

# Continuous phenotype: the score explains 5% of the trait
trait = op.PolygenicScore(r2=0.05)

# Binary phenotype: odds of the disease, per SD of the score
disease = op.PolygenicScore(odds_ratio=1.5)

for score in (trait, disease):
    print(op.plan_score(score).estimate_sample_size(method="formula"))
```

```text
n = 154 participants, none of them in the GWAS
  score: explains 5% of the trait
  power: 80.1%
  test: two-sided linear regression, alpha 0.05
  method: formula
n = 97 cases and 97 controls, none of them in the GWAS
  score: cases score 0.41 SDs higher than controls; odds ratio 1.5 per SD
  power: 80.2%
  test: two-sided t-test, alpha 0.05
  method: formula
```

Publications on polygenic scores report one of these. A trait is tested by linear regression, a disease by comparing the scores of
cases and controls. For two controls per case, use `plan_score(disease, ratio=2)`.

## From GWAS size and heritability

If no score exists yet, its expected accuracy follows from the size of the GWAS and the heritability of the trait:

```python
# Continuous phenotype: no prevalence
score = op.PolygenicScore(heritability=0.3, gwas_n=100_000)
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
# Binary phenotype: with prevalence
disease = op.PolygenicScore(heritability=0.24, gwas_n=(53_386, 77_258),
                            prevalence=0.01)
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
binarized = op.PolygenicScore(heritability=0.3, gwas_n=(30_000, 70_000),
                              prevalence=0.3)

for study in op.plan_score(continuous), op.plan_score(binarized, ratio=70 / 30):
    print(study.estimate_sample_size(method="formula").n_total)
```

```text
76
200
```

Binarizing discards information, so analyse the continuous values if they are available.

With `prevalence`, the heritability must be on the **liability scale**. For a binarized measurement that is approximately normally
distributed, this is the heritability of the original measurement.

## Scores trained in the same study

Without an external GWAS, a score can be trained and tested in the same participants by cross-validation. Omit `gwas_n`, and
specify the number of `folds`:

```python
# Continuous phenotype
score = op.PolygenicScore(heritability=0.2, variants=50_000)
study = op.plan_score(score, folds=5, one_sided=True)
print(study.estimate_power(4500, method="formula"))
```

```text
n = 4500 participants, 5-fold cross-validation (training: 3600)
  score: explains 0.28% of the trait; heritability 0.2, 50,000 independent variants
  power: 81.2%
  test: one-sided linear regression, alpha 0.05
  method: formula
  note: the score explains at most 0.28% of the trait, the theoretical expectation. For schizophrenia, 11% was expected and 7% observed
  note: test the predictions of all folds together. The folds share participants, so an ordinary p-value is too small: use a permutation test, or divide the z-score by 1.41
```

- **Training size.** With 5 folds, each score is trained on 80% of the participants. A larger study therefore also gives a more
  accurate score, which `estimate_sample_size` takes into account.
- **Shared participants.** Every participant is used for training and for testing. The folds together are worth only half as many
  independent participants, and the plan allows for this.
- **Analysis of the real data.** Test the predictions of all folds together, once. An ordinary p-value is too small: with a
  one-sided test at 5%, about 12% of studies without any effect would be significant. Use a permutation test that repeats the
  complete cross-validation with shuffled phenotypes, or divide the z-score by 1.41 (√2).
- **One-sided test.** `one_sided=True` tests only for an effect in the expected direction. It is available for all score plans.

For a binary phenotype, add `prevalence`. `n` is then the number of cases:

```python
binary = op.PolygenicScore(heritability=0.2, variants=50_000, prevalence=0.3)
study = op.plan_score(binary, folds=5, one_sided=True, ratio=70 / 30)

# 1,350 cases and 3,150 controls
print(f"{study.estimate_power(1350, method='formula').power:.0%}")
```

```text
43%
```

### Number of independent variants

`variants` is the effective number of independent variants in the genome, not the number of genotyped variants. It is an
assumption with a large effect on the result, so compare several values:

```python
for variants in (40_000, 50_000, 60_000, 70_000):
    score = op.PolygenicScore(heritability=0.2, variants=variants)
    study = op.plan_score(score, folds=5, one_sided=True)
    result = study.estimate_power(4500, method="formula")
    print(f"{variants:,} variants: {result.power:.0%}")
```

```text
40,000 variants: 88%
50,000 variants: 81%
60,000 variants: 75%
70,000 variants: 69%
```

The default is 60,000. For common variants in Europeans, 50,000 to 60,000 are usual.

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

- **Independent participants.** If the participants were also in the GWAS, the score appears far better than it is. For a score
  trained in the study itself, use [`folds`](#scores-trained-in-the-same-study).
- **Other ancestries:** scores lose much of their R². If half remains, use `portability=0.5`.
- **Age, sex and family history** are not included. The plan tests whether the score predicts at all, not whether it adds to them.
- **Whole genomes:** heritability and `variants=60_000` refer to common variants. The contribution of rare variants is not covered,
  unless they are listed individually as above. omnipower then draws the 50 strongest variants individually, and the others from a
  normal distribution.
- **One score and many proteins:** use `plan_correlation(score, proteins, rho=0.2)`.
