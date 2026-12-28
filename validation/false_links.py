"""How many studies report a link when nothing is linked: the usual p-values against ours.

    uv run python validation/false_links.py [FOLDER]

With a FOLDER of real_cohorts.py: its microbes and metabolites, taken from different people.
Without: simulated panels of 268 x 266 features with more and more zeros, or with only two or three
different values. 1,000 studies each.
"""

import sys
from multiprocessing import Pool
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


def few_values(*shares):
    return lambda rng, n: [rng.choice(len(shares), (n, k), p=shares) for k in (268, 266)]


def real(folder):
    reads, mets = (pd.read_csv(folder / f, sep="\t", index_col=0)
                   for f in ("genera.counts.tsv", "mtb.tsv"))
    share = reads.div(reads.sum(axis=1), axis=0)
    x = share.loc[:, (share > 1e-4).mean() > .5].to_numpy()
    y = mets.loc[:, (mets > 0).mean() > .5].to_numpy()

    def draw(rng, n):
        people = rng.permutation(len(x))
        return x[people[:n]], y[people[n:2 * n]]
    return draw


panels = ({Path(sys.argv[1]).name: real(Path(sys.argv[1]))} if len(sys.argv) > 1
          else {f"{z:.0%} zeros": simulated(z) for z in (0, .2, .3, .4, .5, .8)}
          | {"20% yes": few_values(.8, .2), "50% yes": few_values(.5, .5), "10-80-10%": few_values(.1, .8, .1), "5-90-5%": few_values(.05, .9, .05),
             "yes/no x amounts": lambda rng, n: [rng.random((n, 268)) < .5, rng.normal(size=(n, 266))]})
sizes = (10, 15, 25, 50) if len(sys.argv) > 1 else (15, 25, 50, 100)


def studies(job):
    (name, n), found = job, []
    rng = np.random.default_rng(n)
    for _ in range(1000):
        x, y = panels[name](rng, n)
        found.append([reject(p, .05, "bh").any() for p in (
            _correlation_p(_unit_ranks(x), _unit_ranks(y), None, .05, True, usual), spearman(x, y, None, .05, True))])
    return f"{name:18} {n:3} people: usual {np.mean(found, 0)[0]:6.1%}, ours {np.mean(found, 0)[1]:6.1%}"


if __name__ == "__main__":
    with Pool(4) as pool:
        for line in pool.imap(studies, [(name, n) for name in panels for n in sizes]):
            print(line, flush=True)
