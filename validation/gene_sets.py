"""Plan a pathway analysis from a small real pilot, then try the plan on the other patients.

    uv run python validation/gene_sets.py FOLDER SETS PILOT [SPLITS]

FOLDER  one recount3 study, see real_pilots.py
SETS    tab-separated: gene ID, set ID. The human part of Ensembl2Reactome.txt from
        https://reactome.org/download-data
PILOT   people in the pilot; 0 to count false findings instead
SPLITS  pilots to draw (60), or random splits to look for false findings in (700)

Planted: patients are split at random. In 8 of the sets, half of the genes are lowered 1.3-fold in one
half of the patients. The plan is told which sets, and by how much. Studies have 20 against 20, and
look at 150 of the sets, to save time, and at the genes that the pilot could describe. Every split is
kept in results/.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import hypergeom, norm

import omnipower as op
from omnipower.group_tests import t_test
from omnipower.simulation import reject
from recount import recount

folder, members, PILOT = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
SPLITS = int(sys.argv[4]) if len(sys.argv) > 4 else 60 if PILOT else 700
FOLD, PART, N, CHANGED = 1.3, .5, 20, 8

reads, ill, _, least = recount(folder)
depth = reads.sum(axis=1).to_numpy(float)
scale = depth / depth.mean()
reads = reads.loc[:, reads.div(scale, axis=0).mean() > least]
reads.columns = reads.columns.str.split(".").str[0]
reads = reads.loc[:, ~reads.columns.duplicated()]
listed = pd.read_csv(members, sep="\t", usecols=[0, 1], names=["gene", "set"], dtype=str).drop_duplicates()
listed = listed[listed.gene.isin(reads.columns)]
size = listed.groupby("set").gene.count()
listed = listed[listed.set.isin(size[size.between(15, 200)].index)]
if PILOT:
    listed = listed[listed.set.isin(np.random.default_rng(3).choice(listed.set.unique(), 150, replace=False))]
sets = {k: list(v) for k, v in listed.groupby("set").gene}
reads = reads.loc[:, reads.columns.isin(listed.gene)]       # the others change nothing here
values, ill, names = reads.to_numpy(float), np.flatnonzero(ill), list(sets)
member = csr_matrix(np.array([reads.columns.isin(sets[k]) for k in names], float))
sizes = np.asarray(member.sum(1)).ravel()
if len(ill) < (PILOT + 2 * N if PILOT else 30):
    sys.exit(f"{folder.name} has {len(ill)} patients: too few for this pilot and two groups of others")
print(f"{folder.name}: {len(ill)} patients, {values.shape[1]} genes, {len(sets)} sets", flush=True)


def logs(rows, v=None):
    return np.log((values[rows] if v is None else v) / scale[rows, None] + .5)


def per_person(a, b, member=member):
    both = np.vstack([a, b])
    z = (member @ ((both - both.mean(0)) / np.maximum(both.std(0), 1e-9)).T).T / np.asarray(member.sum(1)).ravel()
    return t_test(z[:len(a)], z[len(a):], moderate=True)


def gene_list(a, b):
    """Over-representation among significant genes, or if those are few, the top 5%."""
    p = t_test(a, b, moderate=True)
    hit = reject(p, .05, "bh")
    hit = hit if hit.sum() >= 10 else p <= np.quantile(p, .05)
    return hypergeom.sf(member @ hit.astype(float) - 1, len(p), sizes, hit.sum())


def gene_ranking(a, b):
    """Do a set's genes rank higher than the others? As if genes were independent."""
    t = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0) + b.var(0) + 1e-9)
    rank, m, p = t.argsort().argsort() + 1.0, sizes, len(t)
    return 2 * norm.sf(np.abs(member @ rank - m * (p + 1) / 2) / np.sqrt(m * (p - m) * (p + 1) / 12))


out = []
for split in range(SPLITS):
    rng = np.random.default_rng([PILOT, split])
    people = rng.permutation(ill)
    if not PILOT:
        a, b = logs(people[:15]), logs(people[15:30])
        out.append([reject(test(a, b), .05, "bh").any() for test in (per_person, gene_list, gene_ranking)])
        continue
    learn, others = people[:PILOT], people[PILOT:]
    seen = np.ptp(values[learn], axis=0) > 0
    known = member[:, seen]
    kept = np.flatnonzero(np.asarray(known.sum(1)).ravel())     # the plan and the studies use the same genes and sets
    known = known[kept]
    chosen, lower = rng.choice(len(kept), CHANGED, replace=False), np.zeros(seen.sum(), bool)
    for k in chosen:
        genes = known[k].indices
        lower[rng.choice(genes, max(1, round(PART * len(genes))), replace=False)] = True
    found = []
    for _ in range(60):
        rows = rng.permutation(others)[:2 * N]
        v = values[rows][:, seen]
        v[:N, lower] = rng.binomial(v[:N, lower].astype(np.int64), 1 / FOLD)     # exactly 1 / FOLD on average
        found.append(reject(per_person(logs(rows[:N], v[:N]), logs(rows[N:], v[N:]), known), .05, "bh")[chosen].mean())
    plan = op.plan_comparison(op.RNASeq.from_pilot(reads.iloc[learn].loc[:, seen], depth=depth[learn]), gene_sets=sets,
                              changed_sets=[names[kept[k]] for k in chosen], fold_change=1 / FOLD, changed_in_set=PART)
    r = plan.estimate_power(N, simulations=40, seed=split)
    out.append((np.mean(found), r.power, *r.power_range))
columns = ["real", "planned", "low", "high"] if PILOT else ["score_per_person", "gene_list", "gene_ranking"]
pd.DataFrame(out, columns=columns).rename_axis("split").astype(float).round(4).to_csv(
    Path(__file__).parent / "results" / f"gene_sets_{folder.name}_{PILOT}.csv", lineterminator="\n")
out = np.array(out, float)
if not PILOT:
    print(f"nothing differs, 15 against 15, {len(out)} studies; reporting a set: score per person {out[:, 0].mean():.0%}, "
          f"gene list {out[:, 1].mean():.0%}, gene ranking {out[:, 2].mean():.0%}")
else:
    real, planned, low, high = out.T
    print(f"pilot of {PILOT}, {len(out)} pilots: planned {planned.mean():.0%}, real {real.mean():.0%}, typically off by "
          f"{np.abs(planned - real).mean():.0%}; real within the range {np.mean((low <= real) & (real <= high)):.0%}, "
          f"range {low.mean():.0%} to {high.mean():.0%}")
