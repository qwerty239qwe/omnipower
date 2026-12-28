"""Do references plan like the tables behind them, and how far apart are labs?

    uv run python validation/references.py
    uv run --with python-calamine --with h5py python validation/references.py FOLDER NAME ...

Without arguments: plans the same study from every reference: 5% of up to 1,000 features change 1.5-fold,
or 4-fold for microbes, with 30 million reads or 100 cells. Then compares studies of the same tissue.

With FOLDER, see build_references.py: plans from these references and from the whole tables, with all features.
Adds them to results/references_whole.csv.
"""

import csv
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

import omnipower as op

RESULTS = Path(__file__).parent / "results"


def needed(layer, simulations=100):
    fold = 4 if isinstance(layer, op.Microbiome) else 1.5
    return op.plan_comparison(layer, fold_change=fold).estimate_sample_size(simulations=simulations).n


def some(layer, most=1000):
    """The same layer with fewer features, to save time."""
    if layer.n_features <= most:
        return layer
    pick = np.random.default_rng(0).choice(layer.n_features, most, replace=False)
    if isinstance(layer, op.SingleCell):
        shown = layer._shown()
        return op.SingleCell(shown["mean"][pick], shown["dispersion"][pick], layer.cells, layer.cell_dispersion[pick])
    if isinstance(layer, op.RNASeq):
        return op.RNASeq(layer.mean[pick], layer.dispersion[pick])
    return type(layer)(layer.cv[pick], missing=layer.missing[pick])


if len(sys.argv) > 1:
    from build_references import RECIPES
    for kind, name, *_, make in RECIPES:
        if name in sys.argv[2:]:
            whole = make()[0]
            own = needed(getattr(op, kind).from_reference(name), 40), needed(whole, 40)
            print(f"{kind} {name}: {own[0]} per group from the reference, {own[1]} from the whole table", flush=True)
            with open(RESULTS / "references_whole.csv", "a", encoding="utf-8", newline="") as f:
                csv.writer(f, lineterminator="\n").writerow([kind, name, *own])
    sys.exit()

rows = []
for ref in op.list_references():
    more = {"RNASeq": {"reads": 30e6}, "Microbiome": {"reads": 30e6}, "SingleCell": {"cells": 100}}
    layer = getattr(op, ref.layer).from_reference(ref.name, **more.get(ref.layer, {}))
    rows.append((ref.layer, ref.tissue.split(",")[0], ref.name, ref.people, needed(some(layer))))
    print(*rows[-1], flush=True)
with open(RESULTS / "references.csv", "w", encoding="utf-8", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows([("layer", "tissue", "study", "people", "n"), *rows])
apart = {}
for a, b in combinations(rows, 2):
    if a[:2] == b[:2]:
        apart.setdefault(a[0], []).append(abs(np.log(a[4] / b[4])))
for kind, v in apart.items():
    print(f"{kind}: two studies of the same tissue differ {np.exp(np.mean(v)):.2f}-fold, "
          f"at most {np.exp(max(v)):.2f} ({len(v)} pairs)")
v = sum(apart.values(), [])
print(f"all: {np.exp(np.mean(v)):.2f}-fold, at most {np.exp(max(v)):.2f} ({len(v)} pairs)")
