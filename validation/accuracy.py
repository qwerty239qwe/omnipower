"""The headline numbers and the chart of the accuracy page, from the comparisons in results/.

    uv run python validation/accuracy.py

Every file there was written by the real_*.py script it is named after. One comparison is one scenario
at one study size, averaged over its splits. All known effects count towards the headline; discoveries are
shown apart, and plans that were misinformed on purpose are in neither. Last come the plans of other
tools, from other_tools.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).parent
CHART = here.parent / "guide/img/accuracy.svg"
rows = pd.concat([pd.read_csv(f) for f in sorted((here / "results").glob("real_*.csv"))], ignore_index=True)
found_something = rows.kind == "discovered"
# How much was significant differs between splits, and planned sizes between pilots: neither is a scenario.
rows.loc[found_something, "scenario"] = rows.scenario[found_something].str.replace(r",.*", "", regex=True)
rows["size"] = rows.n.where((rows.script != "real_pilots") | found_something, 0)
points = rows.groupby(["kind", "study", "script", "cohort", "scenario", "size"], as_index=False).agg(
    n=("n", "mean"), predicted=("predicted", "mean"), found=("found", "mean"),
    after=("after_shrinking", "mean"), splits=("split", "size"))
points["gap"] = 100 * (points.predicted - points.found)
known = points[points.kind == "known"]
seen = points[found_something.any() & (points.kind == "discovered")]
# Of each data set the largest studies of at most 40 (60 people for variants), as on the accuracy page
seen = seen[seen["size"] <= seen.study.map({"variants": 60}).fillna(40)]
seen = seen.loc[seen.groupby(["script", "cohort", "scenario"])["size"].idxmax()]


def describe(name, v):
    size = v.gap.abs()
    print(f"{name:<15}{len(v):3d} comparisons: off by {size.mean():4.1f} on average ({v.gap.mean():+4.1f} with sign), "
          f"{(size <= 5).mean():4.0%} within 5, {(size <= 10).mean():4.0%} within 10, "
          f"from {v.gap.min():+.0f} to {v.gap.max():+.0f}")


def chart():
    left, top, plot, blue, orange, dark = 64, 84, 440, "#257de0", "#f47230", "#191919"

    def x(v):
        return left + v * plot

    def y(v):
        return top + plot - v * plot

    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="640" height="600" viewBox="0 0 640 600" '
           'font-family="system-ui,Segoe UI,sans-serif" font-size="13" fill="#666666">',
           '<title>Predicted against found power</title><rect width="640" height="600" fill="#ffffff"/>',
           f'<text x="24" y="28" font-size="17" font-weight="600" fill="{dark}">Predicted and found power '
           'agree when the effect is known</text>',
           f'<circle cx="30" cy="52" r="5" fill="{blue}"/><text x="42" y="56">True effect known</text>'
           f'<circle cx="190" cy="52" r="5" fill="{orange}"/><text x="202" y="56">Real discoveries, effects '
           'taken as reported</text>']
    for v in (0, .2, .4, .6, .8, 1):
        out.append(f'<path d="M{left} {y(v):.0f}H{left + plot}" stroke="#e7e7e7"/>'
                   f'<text x="{left - 10}" y="{y(v) + 4:.0f}" text-anchor="end">{v:.0%}</text>'
                   f'<text x="{x(v):.0f}" y="{top + plot + 20}" text-anchor="middle">{v:.0%}</text>')
    out.append(f'<path d="M{x(0)} {y(0)}L{x(1)} {y(1)}" stroke="#666666"/>'
               f'<text x="{x(1) + 8}" y="{y(1) + 5}">exact</text>')
    for v, colour in ((known, blue), (seen, orange)):
        out += [f'<circle cx="{x(p.predicted):.1f}" cy="{y(p.found):.1f}" r="4.5" fill="{colour}" '
                f'stroke="#ffffff" stroke-width="1.2"><title>{p.cohort}, {p.scenario}, n = {p.n:.0f}: '
                f'predicted {p.predicted:.0%}, found {p.found:.0%}</title></circle>' for p in v.itertuples()]
    out.append(f'<text x="{left + plot / 2}" y="{top + plot + 46}" text-anchor="middle">Power predicted by '
               f'omnipower</text><text transform="translate(18 {top + plot / 2}) rotate(-90)" '
               'text-anchor="middle">Share really found</text></svg>')
    CHART.write_text("\n".join(out) + "\n", encoding="utf-8")


print("Known effects; gaps are predicted - found, in points of power")
for study, v in known.groupby("study"):
    describe(study, v)
describe("all", known)
print("\nMore than 10 points off")
columns = ["cohort", "scenario", "n", "splits", "predicted", "found", "gap"]
print(known[known.gap.abs() > 10][columns].round(2).to_string(index=False))
print("\nDiscoveries, looked for again")
print(seen[[*columns, "after"]].round(2).to_string(index=False))
chart()

tools = pd.concat([pd.read_csv(f) for f in sorted((here / "results").glob("other_tools_*.csv"))], ignore_index=True)
tools["study"] = tools.data.map(lambda v: "variants" if "GEUVADIS" in v else {
    "genes": "RNA-seq", "taxa": "microbes", "mets": "metabolites"}[v.split("_")[-1]] + (", visits" if "iHMP" in v else ""))
where = ["data", "test", "split", "n"]
real = tools[tools.tool == "TRUTH"].set_index(where).power
plans = tools[~tools.tool.str.startswith("TRUTH")].copy()
plans["gap"] = 100 * (plans.power - real.reindex(pd.MultiIndex.from_frame(plans[where])).to_numpy())
plans["off"] = plans.gap.abs()
print("\nOther tools: how far their predictions are off, on average, in points; with sign in brackets")
v = plans.groupby(["tool", "study"])[["off", "gap"]].mean()
print((v.off.map("{:.1f}".format) + v.gap.map(" ({:+.1f})".format)).unstack().fillna("").to_string())
print("\nSame pilots: error of the tool - error of omnipower, +- standard error over pilots")
each = plans.groupby(["study", "data", "split", "tool"]).off.mean().unstack()
more = each.drop(columns="omnipower").sub(each.omnipower, axis=0)
for study, v in [("all but variants", more.drop("variants")), *more.drop("variants").groupby("study")]:
    print(study, "; ".join(f"{t} {w.mean():+.1f} +- {w.std(ddof=1) / np.sqrt(len(w)):.1f} ({len(w)})"
                           for t in v if len(w := v[t].dropna()) > 1), sep=": ")
print("\nShare of findings that are false in the real studies, by test")
print(tools[tools.tool == "TRUTH"].groupby(["study", "test"])["false"].mean().unstack().round(2).to_string())
