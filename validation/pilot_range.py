"""Does the range that a plan gives for its pilot hold the truth?

    uv run python validation/pilot_range.py FOLDER KIND PEOPLE [FIRST]

FOLDER, KIND  as for real_pilots.py: genes, taxa or mets; or for real_pairs.py, visits: taxa or mets
PEOPLE        in the pilot; at most 30% of the cohort, or pilot and truth would be too alike
FIRST         carry on from this pilot, counted from 0, keeping what an interrupted run has written

40 pilots, or 20 if they are not of 20 people, are drawn from one group of people, and each plans studies in which 5% of the features are
changed by a known amount. The truth is what real studies find, drawn from the whole cohort and, as a
harder test, from the people who were not in the pilot. The n really needed is read off between sizes.
Of genes, 1,000 are used. Results go to results/pilot_range_....csv, for accuracy.py to sum up.
"""

import csv
import sys
from pathlib import Path

import numpy as np

import omnipower as op

if Path(sys.argv[1]).name.startswith("iHMP"):
    import real_pairs as real
    pool, planted, options = np.arange(real.pairs), real.planted, {"paired": True}
else:
    import real_pilots as real
    pool, planted, options = real.pool, real.planted, {}

SIZES, SIMULATIONS = (6, 8, 11, 16, 22, 32), 100
people, name = int(sys.argv[3]), f"{real.folder.name}_{real.kind}"
first, PILOTS = int((*sys.argv, 0)[4]), 40 if people == 20 else 20
assert people <= .3 * len(pool), "the pilot would be too large a part of the cohort"
if real.p > 1000:
    some = np.sort(np.random.default_rng(9).permutation(real.p)[:1000])
    real.values = real.values[:, some]
    if options:
        real.a, real.b = real.a[:, some], real.b[:, some]


def found(rows, features, seed):
    """Share that real studies among these people find, at each size."""
    return [planted(rows, features, n, real.size, round(.05 * len(features)), seed)[0] for n in SIZES]


def needed(share):
    """The n at which 80% would be found; infinite if beyond the largest size."""
    share = np.maximum.accumulate(share)
    return np.interp(.8, share, SIZES) if share[-1] >= .8 else np.inf


_, every = real.learn(pool)
whole = found(pool, every, 0)
with open(Path(__file__).parent / f"results/pilot_range_{name}_{people}.csv", "a" if first else "w", newline="") as file:
    out = csv.writer(file, lineterminator="\n")
    if not first:
        out.writerow(["data", "people", "pilot", "what", "n", "planned", "low", "high", "whole", "others"])
    for b in range(first, PILOTS):
        order = np.random.default_rng([6, b]).permutation(pool)
        layer, features = real.learn(order[:people])
        others = found(order[people:], features, b)
        study = op.plan_comparison(layer, fold_change=real.size, **options)
        for i in (1, 3, 5):
            r = study.estimate_power(SIZES[i], simulations=SIMULATIONS)
            out.writerow([name, people, b, "power", SIZES[i], *np.round([r.power, *r.power_range, whole[i], others[i]], 4)])
        r = study.estimate_sample_size(simulations=SIMULATIONS, max_n=1000)
        out.writerow([name, people, b, "n", "", r.n, r.n_range[0], r.n_range[1] or np.inf,
                      *np.round([needed(whole), needed(others)], 2)])
        file.flush()
print(name, people, "done", flush=True)
