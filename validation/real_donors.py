"""Single cells of 980 donors: learn from a few of them, predict studies of others.

    uv run --with h5py python validation/real_donors.py FOLDER KIND

FOLDER holds OneK1K_updated_14_celltypes_980_donors.h5ad of https://zenodo.org/records/18910121
(2.9 GB). KIND is a cell type in it, e.g. "NK". The first run keeps an extract of it in FOLDER.

5% of the genes are halved in half of the donors. First every donor gives the same number of cells;
then all the cells there are, which differ a lot between donors.
"""

import sys
from pathlib import Path

import numpy as np
from scipy import sparse

import omnipower as op
from omnipower.group_tests import t_test
from omnipower.simulation import reject

folder, kind = Path(sys.argv[1]), sys.argv[2]
PILOTS, STUDIES, SIMULATIONS, MOST = 8, 100, 60, 100
extract = folder / f"{kind.replace(' ', '_')}.npz"
if not extract.exists():
    import h5py
    rng = np.random.default_rng(0)
    with h5py.File(folder / "OneK1K_updated_14_celltypes_980_donors.h5ad", "r") as f:
        x, labels = f["X"], f["obs/cell_label"]
        names = [v.decode() if isinstance(v, bytes) else v for v in labels["categories"][:]]
        mine = np.flatnonzero(labels["codes"][:] == names.index(kind))
        donor, start, width = f["obs/individual/codes"][:], x["indptr"][:], x.attrs["shape"][1]
        order = mine[np.lexsort((rng.random(len(mine)), donor[mine]))]      # random within donor
        first = np.r_[True, np.diff(donor[order]) != 0]
        place = np.arange(len(order)) - np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
        chosen = np.zeros(len(donor), bool)
        chosen[order[place < MOST]] = True
        k = donor.max() + 1
        sums, depth, cells, total, who, genes = 0, np.zeros(k), np.bincount(donor[mine], minlength=k), [], [], None
        kept = []
        for lo in range(0, len(donor), 40_000):
            rows = mine[(mine >= lo) & (mine < lo + 40_000)]
            if not len(rows):
                continue
            hi = min(lo + 40_000, len(donor))
            part = slice(start[lo], start[hi])
            y = sparse.csr_array((x["data"][part].astype(np.float32), x["indices"][part],
                                  start[lo:hi + 1] - start[lo]), shape=(hi - lo, width))[rows - lo]
            if genes is None:
                genes = np.flatnonzero(y.mean(0) > .2)
            d = np.asarray(y.sum(1), float)
            y = y[:, genes]
            add = sparse.csr_array((np.ones(len(rows)), (donor[rows], np.arange(len(rows)))),
                                   shape=(k, len(rows)))
            sums, depth = sums + (add @ y).toarray(), depth + add @ d
            pick = chosen[rows]
            kept.append(y[pick])
            total.append(d[pick])
            who.append(donor[rows][pick])
    y = sparse.vstack(kept, format="csr")
    np.savez(extract, data=y.data, indices=y.indices, indptr=y.indptr, shape=y.shape, sums=sums,
             depth=depth, cells=cells, total=np.concatenate(total), who=np.concatenate(who))

z = np.load(extract)
y = sparse.csr_array((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
who, total, cells = z["who"], z["total"], z["cells"]
genes = np.sort(np.random.default_rng(1).permutation(y.shape[1])[:1000])
y, sums = y[:, genes], z["sums"][:, genes]
rows = {d: np.flatnonzero(who == d) for d in np.unique(who)}
full = np.array([d for d in rows if cells[d] >= MOST])
print(f"{kind}: {len(rows)} donors with {np.median(cells[cells > 0]):.0f} cells (quarter to three quarters: "
      f"{np.quantile(cells[cells > 0], .25):.0f}-{np.quantile(cells[cells > 0], .75):.0f}), {len(full)} with "
      f"{MOST} or more, {len(genes)} genes", flush=True)
# The first k cells of a donor are random ones, so summing them once is enough.
at = {}
for k in (20, 100):
    some = np.concatenate([rows[d][:k] for d in full])
    add = sparse.csr_array((np.ones(len(some)), (who[some], np.arange(len(some)))), shape=(len(cells), len(some)))
    at[k] = (add @ y[some]).toarray(), add @ total[some]


def studies(sums, depth, donors, ok, n, seed):
    """Share of the halved genes found, and share of findings that are false."""
    out, k = [], round(.05 * len(ok))
    for s in range(STUDIES):
        r = np.random.default_rng([seed, n, s])
        pick = r.permutation(donors)[:2 * n]
        v, changed = sums[np.ix_(pick, ok)].copy(), np.zeros(len(ok), bool)
        changed[r.choice(len(ok), k, replace=False)] = True
        v[:n, changed] = r.binomial(v[:n, changed].astype(np.int64), .5)
        logs = np.log(v / (depth[pick] / depth[pick].mean())[:, None] + .5)
        hit = reject(t_test(logs[:n], logs[n:], True), .05, "bh")
        out.append((hit[changed].mean(), (hit & ~changed).sum() / max(hit.sum(), 1)))
    return np.mean(out, 0)


def learn(donors, k, planned):
    some = np.concatenate([rows[d][:k] for d in donors])
    v = y[some]
    ok = np.flatnonzero(np.asarray(v.sum(0)) > 0)
    return op.SingleCell.from_pilot(v[:, ok], donor=who[some], depth=total[some], cells=planned), ok


def power(layer, n):
    return op.plan_comparison(layer, fold_change=.5).estimate_power(n, simulations=SIMULATIONS).power


def report(text, v):
    v = np.array(v)
    print(f"  {text}: found {v[:, 0].mean():.0%} (false {v[:, 1].mean():.1%}), predicted "
          + ", ".join(f"{p.mean():.0%} ({p.min():.0%}-{p.max():.0%})" for p in v[:, 2:].T), flush=True)


for donors, k in ((10, 100), (20, 100), (20, 20)):
    for planned in (20, 100):
        for n in (10, 20):
            out = []
            for q in range(PILOTS):
                order = np.random.default_rng([2, q]).permutation(full)
                layer, ok = learn(order[:donors], k, planned)
                out.append((*studies(*at[planned], order[donors:], ok, n, q), power(layer, n)))
            report(f"pilot {donors} donors x {k} cells, study {n} + {n} donors x {planned} cells", out)

usual = np.array([d for d in rows if cells[d] >= 10])       # as many analysts do
c = cells[usual]
print(f"  All cells of every donor with 10 or more; predicted with their mean number ({c.mean():.0f}), "
      f"with the list of numbers, and from a pilot of 20 such donors with up to {MOST} cells")
for n in (10, 20):
    out = []
    for q in range(PILOTS):
        order = np.random.default_rng([2, q]).permutation(full)
        uneven = np.random.default_rng([3, q]).permutation(usual)[:20]      # at most MOST cells were kept
        guesses = [learn(order[:20], 100, v) for v in (c.mean(), c)] + [learn(uneven, MOST, None)]
        ok, rest = guesses[0][1], np.setdiff1d(usual, order[:20])
        out.append((*studies(sums, z["depth"], rest, ok, n, q), *(power(g, n) for g, _ in guesses)))
    report(f"pilot 20 donors x 100 cells, study {n} + {n} donors", out)
