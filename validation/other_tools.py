"""omnipower and other tools plan the same studies; real people decide who was right.

    uv run python validation/other_tools.py FOLDER KIND WORK [R_LIBRARY ...]

FOLDER, KIND  as for real_pilots.py: genes, taxa or mets; or for real_pairs.py, visits: taxa or mets
WORK          an empty folder for the tables handed to other_tools.R

Every tool gets the same: a table of 20 real people (of their changes, for visits), the size of the change, that 5% of the features
change, and a false discovery rate of 5%. It predicts the power at several sizes. The truth is the share
found when the same change is made to other people of the cohort. Tools plan for different tests, so
each is judged by the test it plans for; see other_tools.R.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import omnipower as op

paired = Path(sys.argv[1]).name.startswith("iHMP")
if paired:
    import real_pairs as real
    pool, pilots = np.arange(real.pairs), 5
else:
    import real_pilots as real
    pool, pilots = real.pool, real.PILOTS

work = Path(sys.argv[3])
work.mkdir(parents=True, exist_ok=True)
name, rows, jobs = f"{real.folder.name}_{real.kind}", [], []
for b in range(pilots):
    order = np.random.default_rng([1, b]).permutation(pool)     # the pilots of real_pilots.py
    pilot, rest = order[:20], order[20:]
    layer, features = real.learn(pilot)
    k = round(.05 * len(features))
    sizes = [n for n in (8, 12, 16, 24, 32) if n <= len(rest) // 2]
    study = op.plan_comparison(layer, fold_change=real.size, paired=paired)
    for n in sizes:
        found, wrong = real.planted(rest, features, n, real.size, k, b)
        r = study.estimate_power(n, simulations=200)
        rows += [("omnipower", "t", b, n, r.power, r.fdr), ("TRUTH", "t", b, n, found, wrong)]
    path = work / f"{name}_{b}"
    for who, part in ((pilot, "pilot"), (rest, "rest")):
        table = (real.logs(real.a[who], who, 0) - real.logs(real.b[who], who, 1))[:, features] if paired else (
            real.values[np.ix_(who, features)])
        np.savetxt(f"{path}_{part}.txt", np.c_[real.depth[who], table].T, fmt="%.10g")
    Path(f"{path}_plan.txt").write_text(f"{real.size} {k} {2 if paired else int(real.counts)} {' '.join(map(str, sizes))}\n")
    jobs.append(subprocess.Popen(["Rscript", str(Path(__file__).with_suffix(".R")), str(path), *sys.argv[4:]],
                                 stdout=open(f"{path}.log", "w"), stderr=subprocess.STDOUT))
    print(f"{name}: pilot {b + 1} planned", flush=True)
assert not any([job.wait() for job in jobs]), "an R job failed; see the .log files"
table = pd.concat([pd.DataFrame(rows, columns=["tool", "test", "split", "n", "power", "false"])]
                  + [pd.read_csv(work / f"{name}_{b}.csv") for b in range(pilots)])
table.insert(0, "data", name)
table.round(4).to_csv(Path(__file__).parent / "results" / f"other_tools_{name}.csv", index=False)
print(table.groupby(["test", "tool", "n"]).power.mean().unstack().round(2).to_string())
