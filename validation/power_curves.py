"""The power curves in the docs, drawn with PowerCurve.plot.

    uv run python validation/power_curves.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

import omnipower as op

matplotlib.rcParams["svg.hashsalt"] = "omnipower"       # the same file every time


def save(name):
    plt.savefig(Path(__file__).parents[1] / f"docs/img/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close()


proteins = op.Proteomics(cv=0.5, features=100)
for fold in (1.3, 1.5, 2):
    plan = op.plan_comparison(proteins, fold_change=fold, changed_fraction=0.1)
    plan.estimate_power_curve(n=range(10, 101, 10), simulations=200).plot(label=f"{fold}-fold")
    print(fold, plan.estimate_sample_size(simulations=200).n)
save("power-curves")

proteins = op.Proteomics.from_reference("Bader2020")
for fold in (1.3, 1.5, 2):
    plan = op.plan_comparison(proteins, fold_change=fold, changed_fraction=0.1)
    ax = plan.estimate_power_curve(n=range(10, 101, 10), simulations=100).plot(label=f"{fold}-fold")
    print(fold, plan.estimate_sample_size().n)
ax.set_title("Case-control study of 856 cerebrospinal fluid proteins")
save("protein-power")

for study in op.list_references(op.RNASeq, tissue="blood"):
    genes = op.RNASeq.from_reference(study.name, reads=30e6)
    plan = op.plan_comparison(genes, fold_change=1.5)
    plan.estimate_power_curve(n=range(10, 81, 10), simulations=10).plot(label=study.name)
save("four-labs")
