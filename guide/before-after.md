# Before and after

For the same people measured twice, tumour and normal tissue of one patient, or matched pairs.

```python
import omnipower as op

study = op.plan_comparison(op.Metabolomics(cv=0.6), fold_change=1.5,
                           paired=True, within_person=0.5)
print(study.estimate_sample_size(method="formula"))
```

```text
n = 17 pairs
  effect: fold change = 1.5
  power: 80.8%, 1 changed feature(s)
  1 test(s), correction: bh, alpha 0.05; paired t-test
  method: formula
```

`n` now counts **pairs**, and so do `n_total` and `n_recruited`. If a pair is two matched people, recruit twice as many.

## How alike are a person's two measurements?

That is `within_person`: the correlation between them when nothing changes, on logs for metabolites, proteins and counts. It
decides how much pairing helps.

```python
for within_person in (0.2, 0.5, 0.8):
    study = op.plan_comparison(op.Metabolomics(cv=0.6), fold_change=1.5,
                               paired=True, within_person=within_person)
    print(within_person, study.estimate_sample_size(method="formula").n)
```

```text
0.2 26
0.5 17
0.8 8
```

With separate groups, the same study needs 31 + 31 people. Values that were typical in real data:

| Data | `within_person` |
|---|---|
| Stool metabolites, two visits | about 0.5 |
| Stool microbes, two visits | 0.1 to 0.5 |
| Tumour against normal tissue | 0.1 to 0.3 |

Better, [learn it from a pilot](pilots.md#people-measured-twice) of people measured twice.

## Add a control arm

!!! warning "Before and after alone cannot show that the treatment worked"
    Time, season or a second measurement can cause the same change.

So measure untreated people twice as well, and compare the changes:

```python
study = op.plan_comparison(op.Metabolomics(cv=0.6), fold_change=1.5,
                           paired=True, control_arm=True, within_person=0.5)
print(study.estimate_sample_size(method="formula"))
```

```text
n = 31 treated and 31 controls, each measured twice
  effect: fold change = 1.5
  power: 80.9%, 1 changed feature(s)
  1 test(s), correction: bh, alpha 0.05; t-test on changes
  method: formula
```

`fold_change` is now the change beyond that of the controls. Expect about twice as many people in *each* arm as you would
need pairs without controls.

## Good to know

- `cohens_d` is in SDs between people, not SDs of the change. Some other tools ask for the second, often written *d*z.
- For counts, `within_person` is the correlation of the true abundances. Counting noise hides part of it: 0.7 looks like
  0.4 at 5 reads, if the dispersion is 0.5.
- For single cells, `within_person` is about how much donors differ, not their cells. Each visit samples new cells, and omnipower adds that by itself.
- Yes/no data can't be paired, and more than two visits aren't covered.
