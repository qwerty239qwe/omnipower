"""Variants against gene expression: 1000 Genomes and GEUVADIS.

    uv run python validation/real_variants.py FOLDER [R_LIBRARY]

FOLDER holds chr22.vcf.gz (1000 Genomes phase 3, chromosome 22) and, from
http://duffel.rail.bio/recount3, gene sums and sra metadata of ERP001942 and the gene annotation
(human.gene_sums.G026.gtf.gz). Europeans only.

Planted: a real variant changes a gene elsewhere in the genome by a known beta. Real: the strongest
variants for chromosome 22 genes are picked, with their betas, in one half of the people and looked
for in the other half. Predicted from those betas as they are, and after shrink_effects, which is told the
threshold for picking a gene. Taking the best of all variants for each gene exaggerates its beta too, and
no p-value cutoff says so: expect some of that to be left.

With an R_LIBRARY that holds powerEQTL (0.3.4 was used), the known effects are also planned with it. It
plans for a Bonferroni correction, so both are compared under that one.
"""

import gzip
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as t_law

import omnipower as op
from omnipower.simulation import pearson, reject
from record import recorder

folder = Path(sys.argv[1])
rng = np.random.default_rng(0)
info = pd.read_csv(folder / "sra.sra.ERP001942.MD.gz", sep="\t")
info["who"] = info.library_name.str.extract(r"((?:HG|NA)\d{5})", expand=False)
info = info.dropna(subset="who").drop_duplicates("who").set_index("who")
population = info.experiment_attributes.str.extract(r"population;;(\w+)", expand=False)
assert population.isin(["CEU", "FIN", "GBR", "TSI", "YRI"]).all()
info = info[population != "YRI"]
copies = {"0|0": 0, "0|1": 1, "1|0": 1, "1|1": 2}       # anything else is an error

with gzip.open(folder / "chr22.vcf.gz", "rt") as f:
    for line in f:
        if line.startswith("#CHROM"):
            people = line.split()
            break
    who = [w for w in info.index if w in set(people)]
    at = [people.index(w) for w in who]
    rows, common = [], re.compile(r";EUR_AF=(0\.\d+);")
    for k, line in enumerate(f):
        if k % 4:
            continue
        m = common.search(line[:3000])
        if m and .05 < float(m[1]) < .95 and "VT=SNP" in line[:3000]:
            calls = line.rstrip("\n").split("\t")
            assert calls[8] == "GT" and "," not in calls[4]
            rows.append([copies[calls[a]] for a in at])
g = np.array(rows, dtype=np.int8).T
g = np.where(g.mean(0) > 1, 2 - g, g)
runs = info.external_id.loc[who]
table = pd.read_csv(folder / "sra.gene_sums.ERP001942.G026.gz", sep="\t", comment="#", index_col=0,
                    usecols=["gene_id", *runs])[runs].T
genes22 = set()
with gzip.open(folder / "human.gene_sums.G026.gtf.gz", "rt") as f:
    for line in f:
        if line.startswith("chr22\t"):
            genes22.add(re.search('gene_id "([^"]+)"', line)[1])
table = (table / 100).round()       # base sums to reads, roughly: pairs of 75 bases
depth = table.sum(axis=1).to_numpy(float)
scale = depth / depth.mean()
table = table.loc[:, table.mean() > 50]
on22 = table.columns.isin(genes22)
y = table.to_numpy(float)
logs = np.log(y / scale[:, None] + .5)
print(f"{len(who)} people, {g.shape[1]} common variants, {on22.sum()} genes on chromosome 22, "
      f"{(~on22).sum()} elsewhere", flush=True)

record = recorder("real_variants", "GEUVADIS")
print("Planted: 20 variants x 20 genes, 5% linked")
SIZE, others = 20, []
for beta in (.5, .8):
    for n in (50, 100, 200):
        found, wrong, strict = [], [], []
        for _ in range(300):
            i = rng.choice(len(who), n, replace=False)
            a, b = rng.choice(g.shape[1], SIZE, replace=False), rng.choice(np.flatnonzero(~on22), SIZE,
                                                                          replace=False)
            x, v = g[np.ix_(i, a)].astype(float), logs[np.ix_(i, b)].copy()
            v = v + beta * logs[:, b].std(0) * x
            grid = tuple(np.indices((SIZE, SIZE)).reshape(2, -1))
            p = pearson(x, v, grid)
            hit = reject(p, .05, "bh").reshape(SIZE, SIZE)
            true = np.eye(SIZE, dtype=bool)
            found.append(hit[true].mean())
            strict.append(reject(p, .05, "bonferroni").reshape(SIZE, SIZE)[true].mean())
            wrong.append((hit & ~true).sum() / max(hit.sum(), 1))
        # beta was added to the real SD here; in the plan it is a share of the final SD
        maf = np.minimum(g.mean(0) / 2, 1 - g.mean(0) / 2)
        few = np.quantile(maf, (np.arange(SIZE) + .5) / SIZE)
        final = beta / np.sqrt(1 + beta**2 * 2 * few * (1 - few))
        plan = op.plan_correlation(op.Genotype(few), op.RNASeq(1000, .05, SIZE), effect_scale="underlying",
                                   betas={(f"X{k + 1}", f"Y{k + 1}"): final[k] for k in range(SIZE)})
        r = plan.estimate_power(n, simulations=300)
        record(study="variants", scenario=f"beta {beta}", kind="known", split=0, n=n, predicted=r.power,
               found=np.mean(found), predicted_false=r.fdr, found_false=np.mean(wrong), studies=300,
               simulations=300)
        print(f"  beta {beta}, n = {n}: found {np.mean(found):.0%} (false {np.mean(wrong):.1%}), "
              f"predicted {r.power:.0%}", flush=True)
        if sys.argv[2:]:
            vector = lambda v: f"c({','.join(map(str, v))})"
            code = (f'.libPaths(c("{sys.argv[2]}", .libPaths())); cat(mean(mapply(function(m, b) powerEQTL::powerEQTL.SLR(MAF = m, '
                    f"slope = b, n = {n}, sigma.y = 1, FWER = .05, nTests = {SIZE**2}), {vector(few)}, {vector(final)})))")
            out = subprocess.run(["Rscript", "-e", code], capture_output=True, text=True, check=True).stdout
            ours = replace(plan.design, correction="bonferroni")
            others += [("GEUVADIS", tool, "slope", 0, n, power) for tool, power in (
                ("TRUTH", np.mean(strict)), ("powerEQTL", float(out.split()[-1])),
                ("omnipower", type(plan)(ours).estimate_power(n, simulations=300).power))]
if others:
    others = pd.DataFrame(others, columns=["data", "tool", "test", "split", "n", "power"])
    others["data"] += np.repeat([f", beta {b}" for b in (.5, .8)], len(others) // 2)
    others.round(4).to_csv(Path(__file__).parent / "results/other_tools_GEUVADIS.csv", index=False)
    print(others.pivot(index=["data", "tool"], columns="n", values="power").round(2).to_string(), flush=True)

print("Real: the best variant per gene, picked in half of the people")
genes = np.flatnonzero(on22)
for split in range(3):
    order = np.random.default_rng([1, split]).permutation(len(who))
    first, second = order[:len(who) // 2], order[len(who) // 2:]
    std = [(v - v.mean(0)) / np.maximum(v.std(0), 1e-9) for v in (g[first].astype(float), logs[np.ix_(first, genes)])]
    r = std[0].T @ std[1] / len(first)
    r[g[first].std(0) == 0] = 0
    best, power_r = np.abs(r).argmax(0), np.abs(r).max(0)
    least = 6 / np.sqrt(len(first) + 36)        # t above 6
    strong = np.flatnonzero(power_r > least)
    if not len(strong):
        print(f"  split {split + 1}: nothing discovered", flush=True)
        continue
    x, v = g[:, best[strong]].astype(float), logs[:, genes[strong]]
    signed = r[best[strong], strong]
    k = len(strong)
    maf = np.clip(x[first].mean(0) / 2, .01, .5)
    betas = signed / np.sqrt(2 * maf * (1 - maf))
    names, df = [(f"X{q + 1}", f"Y{q + 1}") for q in range(k)], len(first) - 2
    strength, threshold = (np.abs(v) * np.sqrt(df / (1 - v**2)) for v in (signed, least))
    betas = dict(zip(names, betas))
    shrunk = op.shrink_effects(betas=betas, p_values=dict(zip(names, 2 * t_law.sf(strength, df))),
                               cutoff=2 * t_law.sf(threshold, df))
    plans = [op.plan_correlation(op.Genotype(maf), op.RNASeq(1000, .05, k), betas=v, tested_pairs=names,
                                 effect_scale="underlying", correction="bonferroni")
             for v in (betas, shrunk)]
    for n in (30, 60, 100):
        found = []
        for _ in range(200):
            i = rng.choice(second, n, replace=False)
            p = pearson(x[i], v[i], (np.arange(k), np.arange(k)))
            found.append(reject(p, .05, "bonferroni").mean())
        before, after = (plan.estimate_power(n, simulations=200).power for plan in plans)
        record(study="variants", scenario="best variant per gene", kind="discovered", split=split, n=n,
               predicted=before, found=np.mean(found), after_shrinking=after, studies=200, simulations=200)
        print(f"  split {split + 1}, {k} variants, n = {n}: found again {np.mean(found):.0%}, "
              f"predicted {before:.0%}, {after:.0%} from shrunk effects", flush=True)
