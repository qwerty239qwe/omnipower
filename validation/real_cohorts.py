"""Compare predicted power with studies resampled from a real cohort.

    uv run python validation/real_cohorts.py FOLDER

FOLDER holds genera.counts.tsv and mtb.tsv of one dataset, e.g. YACHIDA_CRC_2019, from
https://github.com/borenstein-lab/microbiome-metabolome-curated-data (data/processed_data).

The cohort plays the whole population. Ten metabolites keep their real links to the microbes;
all others come from different people, so any finding there is false. Power is the share found
of ten links, one per metabolite, picked at random among those between 0.35 and 0.6.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import omnipower as op
from omnipower.simulation import _unit_ranks, reject, spearman
from record import recorder

folder = Path(sys.argv[1])
reads, mets = (pd.read_csv(folder / f, sep="\t", index_col=0)
               for f in ("genera.counts.tsv", "mtb.tsv"))
assert reads.index.is_unique and reads.index.equals(mets.index), "tables list different people"
depth = reads.sum(axis=1)
reads = reads.loc[:, (reads.div(depth, axis=0) > 1e-4).mean() > .5]
mets = mets.loc[:, (mets > 0).mean() > .5]
mets = mets.loc[:, ~mets.columns.str.endswith(": NA")]
x, y = reads.div(depth, axis=0).to_numpy(), mets.to_numpy()
people, p, q = len(x), x.shape[1], y.shape[1]

rng = np.random.default_rng(11)
true = _unit_ranks(x).T @ _unit_ranks(y)
links = {}                                              # metabolite -> microbe
for i, j in rng.permutation(np.argwhere((abs(true) >= .35) & (abs(true) <= .6))):
    if len(links) < 10 and j not in links and i not in links.values():
        links[int(j)] = int(i)
linked, partner = list(links), list(links.values())
rho = float(abs(true[partner, linked]).mean())
strong = int((abs(true[:, linked]) >= .3).sum())
print(f"{folder.name}: {people} people, {p} microbes x {q} metabolites; mean rho {rho:.2f}, "
      f"{strong} links of 0.3 or more")

tested = tuple(v.ravel() for v in np.indices((p, q)))
targets = np.array(partner) * q + linked


def actual(n, studies=400):
    found = []
    for b in range(studies):
        r = np.random.default_rng([n, b])
        a, other = r.integers(people, size=(2, n))
        ys = y[other]
        ys[:, linked] = y[a][:, linked]
        found.append(reject(spearman(x[a], ys, tested, .05), .05, "bh")[targets].mean())
    return np.mean(found)


# A 40-person pilot, with zeros in the metabolites filled in as half the smallest value.
some = rng.permutation(people)[:40]
few_reads, few_mets = reads.iloc[some], mets.iloc[some]
few_reads = few_reads.loc[:, few_reads.sum() > 0]
few_mets = few_mets.loc[:, few_mets.nunique() > 2]
few_mets = few_mets.where(few_mets > 0, few_mets[few_mets > 0].min() / 2, axis=1)
pilot = (op.Counts.from_pilot(few_reads, depth=depth.iloc[some]), op.LogNormal.from_pilot(few_mets))
plain = (op.Normal(features=p), op.Normal(features=q))


def spread(total):
    """Links anywhere: chosen microbes with ten metabolites each, or ten single links."""
    partners = 1 if total == 10 else 10
    return [op.plan_correlation(*plain, rho=rho, partners=partners,
                                partner_fraction=total / partners / min(p, q))]


def on_ten(layers, partners):
    """Ten random metabolites with `partners` microbes each; five random placements."""
    a, b = layers
    names = [layer.ids or [f"{k}{i + 1}" for i in range(layer.n_features)]
             for layer, k in ((a, "X"), (b, "Y"))]
    studies = []
    while len(studies) < 5:
        chosen = np.repeat(rng.choice(b.n_features, 10, replace=False), partners)
        microbes = np.resize(rng.permutation(a.n_features), len(chosen))    # shared evenly
        pairs = {(names[0][i], names[1][j]): rho for i, j in zip(microbes, chosen)}
        try:
            studies.append(op.plan_correlation(a, b, effect_scale="underlying", pairs=pairs))
        except ValueError as error:     # clashes with the pilot's correlations: try another
            if "cannot all exist" not in str(error):
                raise
    return studies


each = strong // 10
plans = {"one each": spread(10), "all links": spread(strong), "half": spread(strong // 2),
         "pilot, one each": on_ten(pilot, 1), "pilot, all links": on_ten(pilot, each),
         "pilot, half": on_ten(pilot, each // 2)}
rows, record = [], recorder("real_cohorts", folder.name)
for n in (50, 75, 100, 125):
    rows.append({"n": n, "actual": actual(n)} | {
        name: np.mean([s.estimate_power(n, simulations=200 // len(studies)).power
                       for s in studies]) for name, studies in plans.items()})
    for name in plans:
        record(study="links", scenario=name, kind="known" if name == "all links" else "misinformed",
               split=0, n=n, predicted=rows[-1][name], found=rows[-1]["actual"], studies=400,
               simulations=200)
print(pd.DataFrame(rows).round(2).to_string(index=False))
