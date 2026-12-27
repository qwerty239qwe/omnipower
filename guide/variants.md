# Genetic variants

For questions like "does this variant change the level of that protein?"

```python
import omnipower as op

study = op.plan_correlation(op.Genotype(maf=0.3), op.Proteomics(cv=0.5), beta=0.4)
print(study.estimate_sample_size(method="formula"))
```

```text
n = 114 with both measurements
  effect: beta = 0.4
  power: 80.3%, 1 link(s)
  1 test(s), correction: bh, alpha 0.05; assumes no assay noise
  method: formula
```

- `maf` is how common the rarer allele is: 0.3 is 30%.
- `beta` is the change **per copy** of the variant, in SDs of the trait, as genetic studies report it. For proteins,
  metabolites and counts it is in SDs of the log.

The genotype always comes first. The test is linear regression on the number of copies.

## Genome-wide studies

Plan one variant at the genome-wide threshold:

```python
study = op.plan_correlation(op.Genotype(maf=0.3), op.Proteomics(cv=0.5), beta=0.2, alpha=5e-8)
print(study.estimate_sample_size(method="formula").n)
```

```text
2336
```

## Several variants and traits

```python
variants = op.Genotype(maf=[0.3, 0.1], features=["rs1", "rs2"])
proteins = op.Proteomics(cv=0.5, features=["IL6", "TNF"])
study = op.plan_correlation(variants, proteins,
                            betas={("rs1", "IL6"): 0.5, ("rs2", "TNF"): 0.5})
print(f"{study.estimate_power(n=100, simulations=200).power:.0%}")
```

```text
66%
```

For RNA-seq or other counts, add `effect_scale="underlying"`.

## Good to know

- **Betas from papers are usually too large.** [Correct them first](effects.md#dont-copy-effects-from-a-paper-as-they-are).
- **Rare variants:** a small study may have no carriers at all. omnipower counts that as a miss.
- **Many variants summed into one number?** See [Polygenic scores](scores.md).
- **Inherited together:** variants are treated as independent, so list one per block.
- **Not covered:** relatives and mixed ancestry. To compare *carriers* between two groups, use
  [`Binary`](groups.md#yes-or-no).
