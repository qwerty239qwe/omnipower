"""Missing low values, and reads that are shares of a total, on real cohorts.

    uv run python validation/real_assays.py FOLDER

FOLDER holds mtb.tsv, genera.counts.tsv and metadata.tsv of YACHIDA_CRC_2019 or FRANZOSA_IBD_2019,
from https://github.com/borenstein-lab/microbiome-metabolome-curated-data. Controls only.

Missing: complete metabolites have their lowest 30% hidden, after 5% of them were lowered to a
quarter in half of the people. Shares: one or a few common microbes grow tenfold in half of the
people, and every sample is read again to its old depth. Pilots are 20 other people. Absent: microbes
that 20-80% of people carry, described by three numbers each, 5% of them lowered to 10% or 1%.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import omnipower as op
from omnipower.group_tests import t_test
from omnipower.simulation import reject
from record import recorder

folder = Path(sys.argv[1])
rng, record = np.random.default_rng(0), recorder("real_assays", folder.name)
info = pd.read_csv(folder / "metadata.tsv", sep="\t", index_col=0).set_index("Sample")
control = info.index[info["Study.Group"].isin(["Control", "Healthy"])]
assert len(control) > 40, info["Study.Group"].value_counts()


def score(hit, changed):
    return hit[changed].mean(), (hit & ~changed).sum() / max(1, hit.sum())


header = pd.read_csv(folder / "mtb.tsv", sep="\t", index_col=0, nrows=1).columns
some = rng.permutation(header)[:3000]
mets = pd.read_csv(folder / "mtb.tsv", sep="\t", usecols=["Sample", *some]).set_index("Sample")
mets = mets.loc[mets.index.intersection(control)]
mets = mets.loc[:, (mets > 0).all() & (mets.nunique() > 20)].to_numpy(float)
mets = mets[:, :400]
limit = np.quantile(mets, .3, axis=0)
people, p = mets.shape
print(f"{folder.name} missing values: {people} controls, {p} metabolites")
for q in range(3):
    order = np.random.default_rng([1, q]).permutation(people)
    pilot, rest = mets[order[:20]], order[20:]
    ok = (pilot < limit).mean(0) <= .5
    layer = op.Metabolomics.from_pilot(np.where(pilot < limit, np.nan, pilot)[:, ok])
    n = min(20, len(rest) // 2)
    found = []
    for _ in range(200):
        who = rng.permutation(rest)[:2 * n]
        v = mets[np.ix_(who, ok)].copy()
        changed = np.zeros(ok.sum(), bool)
        changed[rng.choice(ok.sum(), round(.05 * ok.sum()), replace=False)] = True
        v[:n, changed] /= 4
        v[v < limit[ok]] = np.nan
        v = np.log(np.where(np.isnan(v), np.nanmin(v, 0) / 2, v))
        found.append(score(reject(t_test(v[:n], v[n:], True), .05, "bh"), changed))
    want = op.plan_comparison(layer, fold_change=.25).estimate_power(n, simulations=200)
    layer.missing = 0 * layer.missing
    naive = op.plan_comparison(layer, fold_change=.25).estimate_power(n, simulations=200)
    real, wrong = np.mean(found, 0)
    for r, kind, told in ((want, "known", ""), (naive, "misinformed", ", not told")):
        record(study="assay effects", scenario="metabolites, 30% too low to detect" + told, kind=kind,
               split=q, n=n, predicted=r.power, found=real, predicted_false=r.fdr, found_false=wrong,
               studies=200, simulations=200)
    print(f"  pilot {q + 1}, n = {n}: found {np.mean(found, 0)[0]:.0%}, predicted {want.power:.0%}, "
          f"{naive.power:.0%} if missing values are ignored", flush=True)

taxa = pd.read_csv(folder / "genera.counts.tsv", sep="\t", index_col=0)
taxa = taxa.loc[taxa.index.intersection(control)]
carried = (taxa > 0).mean()
some = taxa.loc[:, (carried > .2) & (carried < .8)].to_numpy(float)
depth = taxa.sum(axis=1).to_numpy(float)
some = np.round(some / depth[:, None] * 1e6)
# Clearly there when present, so that a zero means absent and not unlucky
some = some[:, some.sum(0) > 20 * (some > 0).sum(0)]
people, p = some.shape
there = np.where(some > 0, some, np.nan)
mean, log_sd, absent = np.nanmean(there, 0), np.nanstd(np.log(there), 0, ddof=1), (some == 0).mean(0)
print(f"{folder.name} absent: {people} controls, {p} microbes that {1 - absent.mean():.0%} carry")
n, k = people // 2, max(1, round(.05 * p))
for size in (.1, .01):
    found = []
    for _ in range(300):
        v = some[rng.permutation(people)[:2 * n]]
        changed = np.zeros(p, bool)
        changed[rng.choice(p, k, replace=False)] = True
        v[:n, changed] = rng.binomial(v[:n, changed].astype(np.int64), size)
        v = np.log(v + .5)
        found.append(score(reject(t_test(v[:n], v[n:], True), .05, "bh"), changed))
    guesses = [op.plan_comparison(layer, fold_change=size, changed_fraction=k / p).estimate_power(
        n, simulations=300) for layer in (op.Microbiome(mean, log_sd, absent=absent),
                                                op.Microbiome(mean, log_sd))]
    real, wrong = np.mean(found, 0)
    for r, kind, told in zip(guesses, ("known", "misinformed"), ("", ", not told")):
        record(study="assay effects", scenario=f"microbes absent in many, to {size}" + told, kind=kind,
               split=0, n=n, predicted=r.power, found=real, predicted_false=r.fdr, found_false=wrong,
               studies=300, simulations=300)
    text = [r.power for r in guesses]
    print(f"  lowered to {size:.0%}, n = {n}: found {np.mean(found, 0)[0]:.0%} (false "
          f"{np.mean(found, 0)[1]:.0%}), predicted {text[0]:.0%}, {text[1]:.0%} without absent", flush=True)

taxa = taxa.loc[:, (taxa.div(taxa.sum(axis=1), axis=0) > 1e-4).mean() > .5].to_numpy(float)
depth = taxa.sum(1)
taxa = np.round(taxa / depth[:, None] * 1e6)     # one depth: a million reads
people, p = taxa.shape
common = np.argsort(-taxa.mean(0))
print(f"{folder.name} shares: {people} controls, {p} microbes")
for grown in (common[:1], common[:3], common[5:8]):
    changed = np.zeros(p, bool)
    changed[grown] = True
    for q in range(6):
        order = np.random.default_rng([2, q]).permutation(people)
        pilot, rest = taxa[order[:20]], order[20:]
        ok = (pilot.max(0) > 0) | changed
        n = min(20, len(rest) // 2)
        found = []
        for _ in range(100):
            who = rng.permutation(rest)[:2 * n]
            v = taxa[np.ix_(who, ok)].copy()
            v[:n, changed[ok]] *= 10
            v = np.array([rng.multinomial(1_000_000, row / row.sum()) for row in v])
            v = np.log(v + .5)
            found.append(score(reject(t_test(v[:n], v[n:], True), .05, "bh"), changed[ok]))
        text, (real, wrong) = [], np.mean(found, 0)
        ranks = [int(np.flatnonzero(common == v)[0]) + 1 for v in grown]
        for shares in (True, False):
            layer = op.Microbiome.from_pilot(pilot[:, ok], compositional=shares)
            names = np.flatnonzero(changed[ok])
            r = op.plan_comparison(layer, fold_changes={f"F{k + 1}": 10 for k in names}).estimate_power(
                n, simulations=200)
            record(study="assay effects", kind="known" if shares else "misinformed", split=q, n=n,
                   scenario=f"microbes ranked {ranks[0]} to {ranks[-1]} grow tenfold" + ("" if shares else ", not told"),
                   predicted=r.power, found=real, predicted_false=r.fdr, found_false=wrong, studies=100,
                   simulations=200)
            text.append(f"{r.power:.0%} (false {r.fdr:.0%})")
        print(f"  microbes ranked {ranks}, pilot "
              f"{q + 1}, n = {n}: found {real:.0%} (false {wrong:.0%}), predicted {text[0]}, "
              f"without shares {text[1]}", flush=True)
