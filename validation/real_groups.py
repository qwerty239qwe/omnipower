"""Compare predicted power with group comparisons made from real metabolite tables.

    uv run python validation/real_groups.py FOLDER

FOLDER holds mtb.tsv and metadata.tsv of one dataset, e.g. YACHIDA_CRC_2019, from
https://github.com/borenstein-lab/microbiome-metabolome-curated-data (data/processed_data).

Healthy people are split at random into two groups, and 5% of the metabolites are multiplied
by a known fold change in one of them. Everything else about the data is real.

Internal check: the pilot is all healthy people, including those tested.
Outside check: the pilot is 20 people, the test uses only the others; 10 different pilots.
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
mets, meta = (pd.read_csv(folder / f, sep="\t", index_col=0) for f in ("mtb.tsv", "metadata.tsv"))
meta = meta.set_index("Sample")
assert mets.index.is_unique and meta.index.is_unique
healthy = meta.index[meta["Study.Group"].isin(["Healthy", "Control"])]
mets = mets.loc[[i for i in mets.index if i in set(healthy)]]
# Repeated visits would not be independent people.
if "Subject" in meta:
    mets = mets[~meta.loc[mets.index, "Subject"].duplicated()]
mets = mets.loc[:, (mets > 0).mean() > .8]
mets = mets.loc[:, ~mets.columns.str.endswith(": NA")]
rng = np.random.default_rng(5)
mets = mets.iloc[:, np.sort(rng.permutation(mets.shape[1])[:1000])]     # enough, and quicker
mets = mets.where(mets > 0, mets[mets > 0].min() / 2, axis=1)
table = mets.to_numpy()
people, p = table.shape
k = round(.05 * p)
print(f"{folder.name}: {people} healthy people, {p} metabolites, {k} changed")


def actual(values, n, fold, studies, seed):
    found, false = [], []
    logs = np.log(values)
    for b in range(studies):
        r = np.random.default_rng([seed, n, b])
        chosen = r.permutation(len(values))[:2 * n]
        a, c = logs[chosen[:n]].copy(), logs[chosen[n:]]
        changed = np.zeros(p, bool)
        changed[r.choice(p, k, replace=False)] = True
        a[:, changed] += np.log(fold)
        hit = reject(t_test(a, c, moderate=True), .05, "bh")
        found.append(hit[changed].mean())
        false.append((hit & ~changed).sum() / max(hit.sum(), 1))
    return np.mean(found), np.mean(false)


def predicted(values, n, fold, simulations):
    r = op.plan_comparison(op.LogNormal.from_pilot(values), fold_change=fold).estimate_power(
        n, simulations=simulations)
    return r.power, r.fdr


half, record = people // 2, recorder("real_groups", folder.name)
for n in (10, min(25, half), min(50, half)):
    for fold in (1.5, 3):
        real, wrong = actual(table, n, fold, 400, 0)
        guess, fdr = predicted(table, n, fold, 300)
        line = (f"n = {n:2d} per group, fold {fold}: found {real:.0%} (false {wrong:.0%}); "
                f"internal {guess:.0%} (false {fdr:.0%})")
        if 2 * n <= people - 20:
            pairs = []
            for b in range(10):
                order = np.random.default_rng([9, b]).permutation(people)
                rest = table[order[20:]]
                (guessed, fdr), (seen, wrong) = (predicted(table[order[:20]], n, fold, 60),
                                                 actual(rest, n, fold, 100, b))
                pairs.append((guessed, seen))
                record(study="two groups", scenario=f"metabolites x {fold}", kind="known", split=b, n=n,
                       predicted=guessed, found=seen, predicted_false=fdr, found_false=wrong,
                       studies=100, simulations=60)
            got, seen = np.array(pairs).T
            line += (f"; 20-person pilots {got.mean():.0%} (from {got.min():.0%} to {got.max():.0%}) "
                     f"for {seen.mean():.0%} found among the others")
        print(line, flush=True)
