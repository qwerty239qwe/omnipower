"""Plan from a small real pilot, then try the plan on the other people of the same cohort.

    uv run python validation/real_pilots.py FOLDER KIND

KIND    FOLDER holds
genes   one recount3 study, SRP035988 (psoriasis) or SRP042228 (childhood Crohn's): gene sums,
        sra and recount_qc metadata from http://duffel.rail.bio/recount3 (annotation G026)
taxa    genera.counts.tsv and metadata.tsv of YACHIDA_CRC_2019 or FRANZOSA_IBD_2019, from
        https://github.com/borenstein-lab/microbiome-metabolome-curated-data
carried the same, as present or absent
mets    mtb.tsv and metadata.tsv of the same

Planted: one group of people is split at random, and 5% of the features are lowered by a known
amount in one half. The pilot is 20 people; the plan is tried on the others.
Real: patients against controls, in three separate sets of people. The pilot is 10 of each. Half of
the others are the discovery set: features significant there, with their sizes, are what the plan
expects. The rest are the evaluation set, where small studies are tried. So "found" is how often a
discovery is found again; some discoveries are false or exaggerated, as in published studies.

Common features are picked, and zeros in metabolites filled in, on the whole cohort beforehand.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import omnipower as op
from omnipower.group_tests import fisher, t_test
from omnipower.simulation import reject
from record import recorder

folder, kind = Path(sys.argv[1]), sys.argv[2]
PILOTS, STUDIES, SIMULATIONS = 5, 150, 100


def genes():
    def read(name):
        return pd.read_csv(folder / f"sra.{name}.{folder.name}.MD.gz", sep="\t",
                           quoting=csv.QUOTE_NONE, low_memory=False).set_index("external_id")
    info, qc = read("sra"), read("recount_qc")
    sums = pd.read_csv(folder / f"sra.gene_sums.{folder.name}.G026.gz", sep="\t", comment="#",
                       index_col=0).T
    assert sums.index.is_unique and set(sums.index) == set(info.index)
    reads = sums.div(qc["star.average_mapped_length"].loc[sums.index], axis=0).round()
    info = info.loc[sums.index]
    reads, info = reads.groupby(info.sample_acc).sum(), info.groupby("sample_acc").first()
    what = info.sample_attributes.str.lower()
    ill = what.str.contains("psoriasis_skin") | what.str.contains("diagnosis;;cd")
    well = what.str.contains("normal_skin") | what.str.contains("diagnosis;;not ibd")
    return reads, ill, well, 10


def cohort(name):
    table = pd.read_csv(folder / name, sep="\t", index_col=0)
    info = pd.read_csv(folder / "metadata.tsv", sep="\t", index_col=0).set_index("Sample")
    assert table.index.is_unique and info.Subject.is_unique
    group = info["Study.Group"].loc[table.index]
    return (table, group.isin(["CD", "Stage_0", "Stage_I_II", "Stage_III_IV"]),
            group.isin(["Healthy", "Control"]), None)


table, ill, well, least = genes() if kind == "genes" else cohort(
    "mtb.tsv" if kind == "mets" else "genera.counts.tsv")
depth = table.sum(axis=1).to_numpy(float)
scale = depth / depth.mean()
if kind == "genes":
    keep = (table.div(scale, axis=0)).mean() > least
elif kind == "mets":
    keep = ((table > 0).mean() > .8) & ~table.columns.str.endswith(": NA")
elif kind == "taxa":
    keep = (table.div(depth, axis=0) > 1e-4).mean() > .5
else:
    keep = (table > 0).mean().between(.1, .9)
table = table.loc[:, keep]
table = table.iloc[:, np.sort(np.random.default_rng(5).permutation(table.shape[1])[:3000])]
if kind == "mets":
    table = table.where(table > 0, table[table > 0].min() / 2, axis=1)
if kind == "carried":
    table = (table > 0).astype(float)
values, ill, well = table.to_numpy(float), np.flatnonzero(ill), np.flatnonzero(well)
p, counts = values.shape[1], kind in ("genes", "taxa")
print(f"{folder.name} {kind}: {len(ill)} patients, {len(well)} controls, {p} features", flush=True)

EFFECT = "odds_ratio" if kind == "carried" else "fold_change"
Layer = {"genes": op.Counts, "taxa": op.Counts, "mets": op.LogNormal, "carried": op.Binary}[kind]


def learn(rows, labels=None):
    """A layer from these people, and which features the pilot could describe."""
    v = values[rows]
    base = v if labels is None else v[labels == "control"]
    ok = base.any(0) & ((base < 1).any(0) | (kind != "carried")) & (np.ptp(v, axis=0) > 0)
    options = {"depth": depth[rows]} if counts else {}
    if labels is not None:
        options.update(groups=labels, **({} if kind == "mets" else {"control": "control"}))
    return Layer.from_pilot(v[:, ok], **options), np.flatnonzero(ok)


def p_values(a, b, rows_a, rows_b):
    if kind == "carried":
        return fisher(a, b)
    if counts:      # as an analyst would: to a common depth first
        a, b = np.log(a / scale[rows_a, None] + .5), np.log(b / scale[rows_b, None] + .5)
    else:
        a, b = np.log(a), np.log(b)
    return t_test(a, b, moderate=True)


def planted(rows, features, n, size, changed_n, seed):
    """Real studies with known changes among these people: share found, share false."""
    out = []
    for b in range(STUDIES):
        r = np.random.default_rng([seed, n, b])
        pick = r.permutation(rows)[:2 * n]
        a, c = values[np.ix_(pick[:n], features)], values[np.ix_(pick[n:], features)]
        changed = np.zeros(len(features), bool)
        changed[r.choice(len(features), changed_n, replace=False)] = True
        if counts:          # losing each read with some probability halves counts exactly
            a[:, changed] = r.binomial(a[:, changed].astype(np.int64), size)
        elif kind == "mets":
            a[:, changed] *= size
        else:
            share = values[np.ix_(rows, features)].mean(0)[changed]
            lower = size / (1 - share + size * share)       # new share / old share
            a[:, changed] *= r.random((n, changed_n)) < lower
        hit = reject(p_values(a, c, pick[:n], pick[n:]), .05, "bh")
        out.append((hit[changed].mean(), (hit & ~changed).sum() / max(hit.sum(), 1)))
    return np.mean(out, 0)


def needed(rows, features, size, changed_n, seed):
    """Smallest n whose real studies find 80%, or None."""
    most = len(rows) // 2
    if planted(rows, features, most, size, changed_n, seed)[0] < .8:
        return None
    lo, hi = 2, most
    while hi - lo > max(1, hi // 25):
        mid = (lo + hi) // 2
        enough = planted(rows, features, mid, size, changed_n, seed)[0] >= .8
        lo, hi = (lo, mid) if enough else (mid, hi)
    return hi


pool = ill if len(ill) > len(well) else well
size = {"genes": .5, "taxa": .1, "mets": .25, "carried": .05}[kind]

if __name__ == "__main__":
    record = recorder("real_pilots", folder.name, kind)
    print(f"Planted: 5% of features at {EFFECT} {size}, aiming for 80%", flush=True)
    for b in range(PILOTS):
        order = np.random.default_rng([1, b]).permutation(pool)
        layer, features = learn(order[:20])
        rest, k = order[20:], round(.05 * len(features))
        study = op.plan_comparison(layer, **{EFFECT: size})
        n = study.estimate_sample_size(simulations=SIMULATIONS).n
        truth = needed(rest, features, size, k, b)
        line = f"  pilot {b + 1}: plan says {n} per group; really needed {truth or 'more than ' + str(len(rest) // 2)}"
        at = min(n, len(rest) // 2)
        found, wrong = planted(rest, features, at, size, k, b)
        guess = study.estimate_power(at, simulations=SIMULATIONS)
        record(study="two groups", scenario=f"{kind}, {EFFECT} {size}", kind="known", split=b, n=at,
               predicted=guess.power, found=found, predicted_false=guess.fdr, found_false=wrong,
               studies=STUDIES, simulations=SIMULATIONS)
        print(f"{line}. At {at}: found {found:.0%} (false {wrong:.1%}), predicted {guess.power:.0%} "
              f"(false {guess.fdr:.1%})", flush=True)

    print("Real differences discovered in some people, looked for in n + n others", flush=True)
    for b in range(PILOTS):
        r = np.random.default_rng([2, b])
        a, c = r.permutation(ill), r.permutation(well)
        pilot = np.r_[a[:10], c[:10]]
        layer, features = learn(pilot, np.repeat(["patient", "control"], 10))
        a, c, try_a, try_c = (v[10:][k::2] for k in (0, 1) for v in (a, c))
        va, vc = values[np.ix_(a, features)], values[np.ix_(c, features)]
        p_seen = p_values(va, vc, a, c)
        real = reject(p_seen, .05, "bh")
        if real.sum() == 0:
            print(f"  pilot {b + 1}: nothing discovered")
            continue
        if kind == "carried":
            x, y = ((v.sum(0) + .5) / (len(v) + 1) for v in (va, vc))
            effect = x / (1 - x) / (y / (1 - y))
        elif counts:
            # Typical values, not averages: a few very high people can dominate an average.
            x, y = (np.log(v / scale[k, None] + .5).mean(0) for v, k in ((va, a), (vc, c)))
            effect = np.exp(x - y)
        else:
            effect = np.exp(np.log(va).mean(0) - np.log(vc).mean(0))
        effect = np.clip(effect, 1e-3, 1e3)
        typical = float(np.exp(np.median(np.abs(np.log(effect[real])))))
        names = {i: layer.ids[i] if layer.ids else f"F{i + 1}" for i in np.flatnonzero(real)}
        sizes = {EFFECT + "s": {name: effect[i] for i, name in names.items()}}
        named = op.plan_comparison(layer, **sizes)
        shrunk = op.plan_comparison(layer, **{EFFECT + "s": op.shrink_effects(
            **sizes, p_values={name: p_seen[i] for i, name in names.items()}, cutoff=p_seen[real].max())})
        one = op.plan_comparison(layer, **{EFFECT: typical}, changed_fraction=real.mean())
        most = min(len(try_a), len(try_c))
        for n in sorted({min(v, most) for v in (10, 20, 40)}):
            found = []
            for s in range(STUDIES):
                q = np.random.default_rng([3, b, n, s])
                i, j = q.permutation(try_a)[:n], q.permutation(try_c)[:n]
                hit = reject(p_values(values[np.ix_(i, features)], values[np.ix_(j, features)], i, j),
                             .05, "bh")
                found.append(hit[real].mean())
            named_power, shrunk_power = (v.estimate_power(n, simulations=40).power for v in (named, shrunk))
            record(study="two groups", scenario=f"{kind}, {real.mean():.0%} significant", kind="discovered",
                   split=b, n=n, predicted=named_power, found=np.mean(found), after_shrinking=shrunk_power,
                   studies=STUDIES, simulations=40)
            print(f"  pilot {b + 1}, n = {n}: {real.sum()} discovered ({real.mean():.0%}), typically {typical:.2f}-fold; found again "
                  f"{np.mean(found):.0%}; predicted {named_power:.0%} "
                  f"with each effect given, {shrunk_power:.0%} "
                  f"after shrinking them, {one.estimate_power(n, simulations=40).power:.0%} with the "
                  "typical one", flush=True)
