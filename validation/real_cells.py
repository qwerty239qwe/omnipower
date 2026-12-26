"""Single cells: learn from 20 or 100 cells per donor, predict studies with other numbers of cells.

    uv run python validation/real_cells.py FOLDER

FOLDER holds GSE96583_RAW.tar and GSE96583_batch2.total.tsne.df.tsv.gz of GEO series GSE96583:
blood cells of 8 lupus patients (the untreated half is used).

Studies: the 8 donors are split 4 against 4 at random, new cells are drawn from each, and 5% of the
genes are halved in one side. The pilot is the same 8 donors, so this tests the arithmetic of cells
and donors, not how well a pilot speaks for other people.
"""

import gzip
import io
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

import omnipower as op
from omnipower.group_tests import t_test
from omnipower.simulation import reject

folder = Path(sys.argv[1])
with tarfile.open(folder / "GSE96583_RAW.tar") as tar:
    raw = gzip.decompress(tar.extractfile("GSM2560248_2.1.mtx.gz").read())
    barcodes = gzip.decompress(tar.extractfile("GSM2560248_barcodes.tsv.gz").read()).decode().split()
y = mmread(io.BytesIO(raw), spmatrix=False).T.tocsr()
info = pd.read_csv(folder / "GSE96583_batch2.total.tsne.df.tsv.gz", sep="\t")
info = info[info.stim == "ctrl"]
assert list(info.index) == barcodes and len(barcodes) == y.shape[0]
rng = np.random.default_rng(0)

for kind in ("CD4 T cells", "CD14+ Monocytes", "B cells"):
    mine = ((info.multiplets == "singlet") & (info.cell == kind)).to_numpy()
    cells, who = y[np.flatnonzero(mine)], info.ind.to_numpy()[mine]
    total = cells.sum(1)
    keep = np.flatnonzero(cells.mean(0) > .2)
    cells = cells[:, keep].toarray()
    donors = np.unique(who)

    def pick(k):
        return [rng.choice(np.flatnonzero(who == d), k, replace=(who == d).sum() < k) for d in donors]

    pilots = {k: np.concatenate(pick(k)) for k in (20, 100)}
    print(f"{kind}: {len(donors)} donors, {len(keep)} genes", flush=True)
    changed_n = round(.05 * len(keep))
    for k in (10, 20, 50, 100):
        want = {}
        for size, rows in pilots.items():
            ok = cells[rows].any(0)
            layer = op.SingleCell.from_pilot(cells[np.ix_(rows, ok)], donor=who[rows],
                                             depth=total[rows], cells=k)
            want[size] = op.plan_comparison(layer, fold_change=.5).estimate_power(
                4, simulations=200).power
        out = []
        for _ in range(200):
            picked = pick(k)
            sums = np.array([cells[r].sum(0) for r in picked])
            depth = np.array([total[r].sum() for r in picked])
            order = rng.permutation(8)
            changed = np.zeros(len(keep), bool)
            changed[rng.choice(len(keep), changed_n, replace=False)] = True
            cases = np.ix_(order[:4], changed)
            sums[cases] = rng.binomial(sums[cases].astype(np.int64), .5)
            logs = np.log(sums / (depth / depth.mean())[:, None] + .5)
            hit = reject(t_test(logs[order[:4]], logs[order[4:]], True), .05, "bh")
            out.append((hit[changed].mean(), (hit & ~changed).sum() / max(1, hit.sum())))
        found, wrong = np.mean(out, 0)
        print(f"  {k} cells, 4 against 4 donors: found {found:.0%} (false {wrong:.1%}), "
              f"predicted {want[20]:.0%} from 20 cells per donor, {want[100]:.0%} from 100", flush=True)
    # Cells as if they were people, without any real difference
    share = []
    for _ in range(50):
        order = rng.permutation(donors)
        case = np.isin(who, order[:4])
        logs = np.log1p(cells / total[:, None] * total.mean())
        share.append((t_test(logs[case], logs[~case], False) <= .05).mean())
    print(f"  cells treated as people, no difference: {np.mean(share):.0%} of genes have p <= .05",
          flush=True)
