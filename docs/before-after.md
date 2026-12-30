# Paired designs

For repeated measurements of the same participants, tumour and normal tissue of one patient, or matched pairs.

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

`n` is the number of **pairs**, as are `n_total` and `n_recruited`. For matched pairs of two people, recruit twice as many
participants.

## Within-person correlation

`within_person` is the correlation between the two measurements of a person in the absence of change, on the log scale for
metabolites, proteins and counts. It determines the benefit of pairing:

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

With independent groups, the same study requires 31 + 31 participants. Typical values in real data:

| Data | `within_person` |
|---|---|
| Stool metabolites, two visits | about 0.5 |
| Stool microbes, two visits | 0.1 to 0.5 |
| Tumour against normal tissue | 0.1 to 0.3 |

Preferably, [estimate it from a pilot](pilots.md#repeated-measurements) with repeated measurements.

## Control arm

!!! warning "A before-after comparison alone does not demonstrate a treatment effect"
    Time, season or the repeated measurement itself can cause the same change.

With `control_arm=True`, untreated participants are also measured twice, and the changes are compared:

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

`fold_change` is then the change beyond that of the controls. *Each* arm needs approximately twice as many participants as the
number of pairs without controls.

## Notes

- `cohens_d` is in SDs between participants, not SDs of the change. Some other tools use the latter, often written *d*z.
- For counts, `within_person` is the correlation of the true abundances. Counting noise hides part of it: 0.7 appears as 0.4 at 5
  reads, if the dispersion is 0.5.
- For single cells, `within_person` refers to variation between donors, not between cells. The sampling of new cells at each visit
  is included automatically.
- **Not supported:** paired binary data, and more than two visits.
