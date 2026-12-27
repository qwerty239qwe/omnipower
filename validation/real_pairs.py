"""Plan a paired study from 10 real pairs, then try the plan on the other pairs.

    uv run python validation/real_pairs.py FOLDER KIND [PAIRS]

KIND    FOLDER holds
genes   one TCGA project from http://duffel.rail.bio/recount3, e.g. TCGA_KIRC: gene sums, tcga
        and recount_qc metadata (annotation G026). Pairs: tumour and normal tissue of a patient
taxa    genera.counts.tsv and metadata.tsv of iHMP_IBDMDB_2019, from
        https://github.com/borenstein-lab/microbiome-metabolome-curated-data
mets    mtb.tsv (unzipped) and metadata.tsv of the same. Pairs: two visits of a person

Genes: three separate sets of patients. After the 10 pilot pairs, half of the others are the
discovery set: genes significant there, with their typical change, are what the plan expects. The
rest are the evaluation set, where small studies look for them again. Visits: 5% of the features
are lowered by a known amount in one of the two, picked at random.

With PAIRS, for visits: 24 pilots of that many pairs, and studies of 15 pairs, or of 20 + 20 people
with a control arm: other people with two visits and no change.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import omnipower as op
from omnipower.group_tests import paired_t_test, t_test
from omnipower.simulation import reject
from record import recorder

folder, kind = Path(sys.argv[1]), sys.argv[2]
PILOTS, STUDIES, SIMULATIONS = 5, 150, 100
rng = np.random.default_rng(5)


def genes():
    name = folder.name.removeprefix("TCGA_")

    def read(part):
        return pd.read_csv(folder / f"tcga.{part}.{name}.MD.gz", sep="\t", low_memory=False,
                           quoting=csv.QUOTE_NONE).set_index("external_id")
    info, qc = read("tcga"), read("recount_qc")
    info = pd.DataFrame({"who": info.tcga_barcode.str[:12], "kind": info.tcga_barcode.str[13:15]})
    info = info[info.kind.isin(["01", "11"])].drop_duplicates()     # tumour, normal
    first, second = (info[info.kind == k].reset_index().set_index("who").external_id
                     for k in ("01", "11"))
    who = first.index.intersection(second.index)
    rows = [*first[who], *second[who]]
    sums = pd.read_csv(folder / f"tcga.gene_sums.{name}.G026.gz", sep="\t", comment="#",
                       index_col=0, usecols=["gene_id", *rows]).T.loc[rows]
    return sums.div(qc["star.average_mapped_length"].loc[rows], axis=0).round(), len(who)


def visits(name):
    info = pd.read_csv(folder / "metadata.tsv", sep="\t", index_col=0).set_index("Sample")
    columns = pd.read_csv(folder / name, sep="\t", index_col=0, nrows=1).columns
    if len(columns) > 20_000:
        columns = rng.choice(columns, 6000, replace=False)
    table = pd.read_csv(folder / name, sep="\t", usecols=["Sample", *columns])
    table = table.set_index("Sample")
    assert table.index.is_unique and info.index.is_unique
    info = info.loc[table.index].sample(frac=1, random_state=1)     # any two visits, any order
    info = info[info.groupby("Subject").Subject.transform("size") >= 2]
    turn = info.groupby("Subject").cumcount()
    first, second = (info[turn == k].reset_index().set_index("Subject").Sample for k in (0, 1))
    return table.loc[[*first, *second[first.index]]], len(first)


table, pairs = genes() if kind == "genes" else visits(
    "mtb.tsv" if kind == "mets" else "genera.counts.tsv")
depth = table.sum(axis=1).to_numpy(float)
scale = depth / depth.mean()
keep = {"genes": lambda: table.div(scale, axis=0).mean() > 10,
        "mets": lambda: (table > 0).mean() > .8,
        "taxa": lambda: (table.div(depth, axis=0) > 1e-4).mean() > .5}[kind]()
table = table.loc[:, keep]
table = table.iloc[:, np.sort(rng.permutation(table.shape[1])[:3000])]
if kind == "mets":
    table = table.where(table > 0, table[table > 0].min() / 2, axis=1)
counts, values = kind != "mets", table.to_numpy(float)
a, b, p = values[:pairs], values[pairs:], values.shape[1]
print(f"{folder.name} {kind}: {pairs} pairs, {p} features", flush=True)
Layer = {"genes": op.RNASeq, "taxa": op.Microbiome, "mets": op.Metabolomics}[kind]


def logs(v, rows, half):
    return np.log(v / scale[half * pairs + rows, None] + .5) if counts else np.log(v)


def learn(who):
    both = np.r_[who, who + pairs]
    v = values[both]
    ok = (np.ptp(np.log(v[:len(who)] + .5) - np.log(v[len(who):] + .5), axis=0) > 0) \
        & v[len(who):].any(0)
    options = dict(depth=depth[both], control="b") if counts else {}
    return Layer.from_pilot(v[:, ok], groups=np.repeat(["a", "b"], len(who)),
                            person=np.tile(who, 2), **options), np.flatnonzero(ok)


def planted(rest, features, n, size, k, seed, arm=False):
    out = []
    for s in range(STUDIES):
        r = np.random.default_rng([seed, n, s])
        order = r.permutation(rest)
        who = order[:n]
        first, second = a[np.ix_(who, features)], b[np.ix_(who, features)]
        changed = np.zeros(len(features), bool)
        changed[r.choice(len(features), k, replace=False)] = True
        first[:, changed] = (r.binomial(first[:, changed].astype(np.int64), size) if counts
                             else first[:, changed] * size)
        first, second = logs(first, who, 0), logs(second, who, 1)
        if arm:
            others = order[n:2 * n]
            still = (logs(a[np.ix_(others, features)], others, 0)
                     - logs(b[np.ix_(others, features)], others, 1))
            p_values = t_test(first - second, still, True)
        else:
            p_values = paired_t_test(first, second, True)
        hit = reject(p_values, .05, "bh")
        out.append((hit[changed].mean(), (hit & ~changed).sum() / max(hit.sum(), 1)))
    return np.mean(out, 0)


size = {"taxa": .1, "mets": .25, "genes": None}[kind]

if __name__ == "__main__":
    record = recorder("real_pairs", folder.name, *sys.argv[2:])
    if len(sys.argv) > 3 and kind != "genes":
        learned, rows = int(sys.argv[3]), []
        assert pairs - learned >= 40, "too few people for studies of 20 + 20"
        few = np.random.default_rng(0).permutation(p)[:400]
        a, b = a[:, few], b[:, few]
        values = np.r_[a, b]
        for q in range(24):
            order = np.random.default_rng([4, q]).permutation(pairs)
            layer, features = learn(order[:learned])
            k = round(.05 * len(features))
            rows.append([v for arm, n in ((False, 15), (True, 20)) for v in (
                planted(order[learned:], features, n, size, k, q, arm=arm)[0],
                op.plan_comparison(layer, paired=True, control_arm=arm, fold_change=size).estimate_power(
                    n, simulations=60).power)])
        rows = np.array(rows)
        for name, v in (("15 pairs", rows[:, :2]), ("20 + 20 with a control arm", rows[:, 2:])):
            gap = v[:, 1] - v[:, 0]
            for q, (found, predicted) in enumerate(v):
                record(study="pairs", scenario=f"{kind}, pilot of {learned} pairs, {name}", kind="known",
                       split=q, n=int(name[:2]), predicted=predicted, found=found, studies=STUDIES,
                       simulations=60)
            print(f"  pilots of {learned}: {name} found {v[:, 0].mean():.0%}, predicted {v[:, 1].mean():.0%}, "
                  f"gap {gap.mean():.1%} +- {gap.std() / np.sqrt(len(gap)):.1%}", flush=True)
        sys.exit()
    for q in range(PILOTS):
        order = np.random.default_rng([1, q]).permutation(pairs)
        layer, features = learn(order[:10])
        rest = order[10:]
        head = f"  pilot {q + 1} (median within_person {np.median(layer.within):.2f})"
        if kind == "genes":
            rest, held = rest[::2], rest[1::2]
            change = logs(a[np.ix_(rest, features)], rest, 0) - logs(b[np.ix_(rest, features)], rest, 1)
            p_seen = paired_t_test(change, 0 * change, True)
            real = reject(p_seen, .05, "bh")
            if not real.any():
                print(f"{head}: nothing discovered", flush=True)
                continue
            effect = np.exp(change.mean(0))
            sizes = {f"F{i + 1}": effect[i] for i in np.flatnonzero(real)}
            study = op.plan_comparison(layer, paired=True, fold_changes=sizes)
            shrunk = op.plan_comparison(layer, paired=True, fold_changes=op.shrink_effects(
                fold_changes=sizes, cutoff=p_seen[real].max(),
                p_values={f"F{i + 1}": p_seen[i] for i in np.flatnonzero(real)}))
            change = logs(a[np.ix_(held, features)], held, 0) - logs(b[np.ix_(held, features)], held, 1)
            for n in sorted({min(v, len(held)) for v in (5, 10, 20)}):
                found = []
                for s in range(STUDIES):
                    pick = np.random.default_rng([3, q, n, s]).permutation(len(held))[:n]
                    hit = reject(paired_t_test(change[pick], 0 * change[pick], True), .05, "bh")
                    found.append(hit[real].mean())
                before, after = (v.estimate_power(n, simulations=40).power for v in (study, shrunk))
                record(study="pairs", scenario=f"{kind}, {real.mean():.0%} significant", kind="discovered",
                       split=q, n=n, predicted=before, found=np.mean(found), after_shrinking=after,
                       studies=STUDIES, simulations=40)
                print(f"{head}, n = {n}: {real.mean():.0%} of genes discovered; found again "
                      f"{np.mean(found):.0%}, predicted {before:.0%}, {after:.0%} from shrunk effects",
                      flush=True)
            continue
        study, k = op.plan_comparison(layer, paired=True, fold_change=size), round(.05 * len(features))
        n = study.estimate_sample_size(simulations=SIMULATIONS).n
        lo, hi = 2, len(rest)
        reachable = planted(rest, features, hi, size, k, q)[0] >= .8
        if not reachable:
            lo = hi
        while hi - lo > 1:
            mid = (lo + hi) // 2
            enough = planted(rest, features, mid, size, k, q)[0] >= .8
            lo, hi = (lo, mid) if enough else (mid, hi)
        at = min(n, len(rest))
        found, wrong = planted(rest, features, at, size, k, q)
        print(f"{head}: plan says {n} pairs, really needed {hi if reachable else f'more than {hi}'}; "
              f"at {at} pairs found {found:.0%} "
              f"(false {wrong:.1%})", flush=True)
