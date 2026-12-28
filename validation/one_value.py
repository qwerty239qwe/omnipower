"""What does it cost to give every feature the same typical numbers?

    uv run python validation/one_value.py FOLDER [mets|taxa]

FOLDER  one recount3 study, or YACHIDA_CRC_2019 or FRANZOSA_IBD_2019, see real_pilots.py

Plans the same study three times: with the median feature of a real cohort for all, with each feature's own
numbers, and from the whole table, which also knows what moves together. 5% of the features change 2-fold, or
5-fold for microbes. Genes come from patients and controls, with the difference between them taken out;
metabolites and microbes from healthy people only. Every table is kept in results/.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import omnipower as op

folder, kind = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "genes"
if kind == "genes":
    from recount import recount
    reads, ill, well, least = recount(folder)
    used = ill | well
    reads, groups = reads[used], np.where(ill[used], "ill", "well")
    depth = reads.sum(axis=1).to_numpy(float)
    kept = np.flatnonzero(reads.div(depth / depth.mean(), axis=0).mean() > least)
    table = reads.iloc[:, np.random.default_rng(0).choice(kept, 1500, replace=False)]
    whole = op.RNASeq.from_pilot(table, groups=groups, depth=depth, control="well")
    layer, numbers = op.RNASeq, dict(mean=whole.mean, dispersion=whole.dispersion)
else:
    table = pd.read_csv(folder / ("mtb.tsv" if kind == "mets" else "genera.counts.tsv"), sep="\t", index_col=0)
    status = pd.read_csv(folder / "metadata.tsv", sep="\t", index_col=0).set_index("Sample")["Study.Group"]
    table = table[status.reindex(table.index).isin(["Healthy", "Control"]).to_numpy()]
    if kind == "mets":
        table = table.loc[:, (table > 0).mean() > .95]
        table = table.where(table > 0)
        whole = op.Metabolomics.from_pilot(table.fillna(table.min() / 2))
        layer, numbers = op.Metabolomics, dict(cv=whole.cv)
    else:
        depth = table.sum(axis=1).to_numpy(float)
        table = table.loc[:, (table.div(depth, axis=0) > 1e-4).mean() > .5]
        whole = op.Microbiome.from_pilot(table, depth=depth)
        layer, numbers = op.Microbiome, dict(mean=whole.mean, log_sd=whole.log_sd)

k, rows = table.shape[1], []
for name, data in {"one typical number": layer(**{key: np.median(v) for key, v in numbers.items()}, features=k),
                   "one per feature": layer(**numbers, features=k), "the whole table": whole}.items():
    study = op.plan_comparison(data, fold_change=5 if kind == "taxa" else 2)
    rows.append({"told": name, "n": study.estimate_sample_size(simulations=200).n} | {
        f"power at {n}": round(study.estimate_power(n, simulations=200).power, 3) for n in (8, 16, 32)})
result = pd.DataFrame(rows)
result.to_csv(Path(__file__).parent / f"results/one_value_{folder.name}_{kind}.csv", index=False)
print(f"{folder.name}: {len(table)} people\n{whole}\n{result.to_string(index=False)}")
