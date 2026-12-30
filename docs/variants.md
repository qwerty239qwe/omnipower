# Genetic association

For the effect of a genetic variant on a measured trait, such as a protein level.

```python
import omnipower as op

study = op.plan_correlation(op.Genotype(maf=0.3), op.Proteomics(cv=0.5),
                            beta=0.4)
print(study.estimate_sample_size(method="formula"))
```

```text
n = 114 with both measurements
  effect: beta = 0.4
  power: 80.3%, 1 link(s)
  1 test(s), correction: bh, alpha 0.05; assumes no assay noise
  method: formula
```

- `maf` is the minor allele frequency: 0.3 is 30%.
- `beta` is the change **per copy** of the variant, in SDs of the trait, as reported by genetic studies. For proteins,
  metabolites and counts it is in SDs of the log.

The genotype is always the first argument. The test is linear regression on the number of copies.

## Genome-wide studies

Plan for one variant at the genome-wide threshold:

```python
study = op.plan_correlation(op.Genotype(maf=0.3), op.Proteomics(cv=0.5),
                            beta=0.2, alpha=5e-8)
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

## Notes

- **Published betas are usually too large.** [Correct them first](effects.md#published-effect-sizes).
- **Rare variants:** a small study may include no carriers. This counts as a missed effect.
- **Many variants combined into one score:** see [Polygenic scores](scores.md).
- **Linkage disequilibrium:** variants are treated as independent, so list one per block.
- **Not supported:** relatives and mixed ancestry. To compare *carriers* between two groups, use
  [`Binary`](groups.md#binary-data).
