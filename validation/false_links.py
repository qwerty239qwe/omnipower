"""How many studies report a link when nothing is linked: the usual p-values against ours.

    uv run python validation/false_links.py [FOLDER]

With a FOLDER of real_cohorts.py: its microbes and metabolites, taken from different people.
Without: simulated panels of 268 x 266 features with more and more zeros. About a minute each.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import stdtr

from omnipower.simulation import _correlation_p, _unit_ranks, reject, spearman


def usual(r, n, pairs):
    r = np.clip(r, -1 + 1e-15, 1 - 1e-15)
    return 2 * stdtr(n - 2, -np.abs(r) * np.sqrt((n - 2) / (1 - r**2)))


def simulated(zeros):
    lowest = np.quantile(np.random.default_rng(0).normal(size=100_000), zeros) if zeros else -np.inf
    return lambda rng, n: [np.maximum(rng.normal(size=(n, k)), lowest) for k in (268, 266)]


def real(folder):
    reads, mets = (pd.read_csv(folder / f, sep="\t", index_col=0)
                   for f in ("genera.counts.tsv", "mtb.tsv"))
    share = reads.div(reads.sum(axis=1), axis=0)
    x = share.loc[:, (share > 1e-4).mean() > .5].to_numpy()
    y = mets.loc[:, (mets > 0).mean() > .5].to_numpy()
    print(f"{folder.name}: {x.shape[1]} microbes x {y.shape[1]} metabolites; "
          f"zeros {(x == 0).mean():.0%} and {(y == 0).mean():.0%}")

    def draw(rng, n):
        people = rng.permutation(len(x))
        return x[people[:n]], y[people[n:2 * n]]
    return draw


panels = ({"real": real(Path(sys.argv[1]))} if len(sys.argv) > 1
          else {f"{z:.0%} zeros": simulated(z) for z in (0, .2, .3, .4, .5, .8)})
sizes = (10, 15, 25, 50) if len(sys.argv) > 1 else (15, 25, 50, 100)
for name, draw in panels.items():
    for n in sizes:
        rng, found, end = np.random.default_rng(n), [], time.time() + 60 / len(panels) / len(sizes)
        while time.time() < end or len(found) < 400:
            x, y = draw(rng, n)
            found.append([reject(p, .05, "bh").any() for p in (
                _correlation_p(_unit_ranks(x), _unit_ranks(y), None, .05, True, usual),
                spearman(x, y, None, .05, True))])
        old, new = np.mean(found, 0)
        print(f"{name:10} {n:3} people: usual {old:6.1%}, ours {new:6.1%}   ({len(found)} studies)", flush=True)
