"""The headline numbers and the chart of the accuracy page, from the comparisons in results/.

    uv run python validation/accuracy.py

Every file there was written by the real_*.py script it is named after. One comparison is one scenario
at one study size, averaged over its splits. All known effects count towards the headline; discoveries are
shown apart, and plans that were misinformed on purpose are in neither. Last come the plans of other
tools, from other_tools.py, and the ranges that allow for a small pilot, from pilot_range.py.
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
           '<title>Predicted against observed power</title><rect width="640" height="600" fill="#ffffff"/>',
           f'<text x="24" y="28" font-size="17" font-weight="600" fill="{dark}">Predicted and observed power '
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
                f'predicted {p.predicted:.0%}, observed {p.found:.0%}</title></circle>' for p in v.itertuples()]
    out.append(f'<text x="{left + plot / 2}" y="{top + plot + 46}" text-anchor="middle">Power predicted by '
               f'omnipower</text><text transform="translate(18 {top + plot / 2}) rotate(-90)" '
               'text-anchor="middle">Observed power</text></svg>')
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

ranges = pd.concat([pd.read_csv(f) for f in sorted((here / "results").glob("pilot_range_*.csv"))], ignore_index=True)
# Where even the largest real studies found less than 80%, the n really needed is unknown: leave it out.
ranges = ranges[(ranges.what == "power") | np.isfinite(ranges.whole) & np.isfinite(ranges.others)]
for truth in ("whole", "others"):
    ranges[truth + "_in"] = (ranges.low <= ranges[truth]) & (ranges[truth] <= ranges.high)
ranges["outside"] = np.maximum(ranges.low - ranges.whole, ranges.whole - ranges.high)
ranges["hopeful"] = np.where(ranges.what == "power", ranges.low > ranges.whole, ranges.high < ranges.whole)
ranges["low"], ranges["high"] = ranges.low.replace(np.inf, 1000), ranges.high.replace(np.inf, 1000)
print("\nRanges for small pilots: share that hold the truth in the whole cohort, and among other people")


def held(v):
    each = v.groupby(["data", "people", "pilot"]).whole_in.all()
    return pd.Series({"checks": len(v), "pilots": len(each), "all sizes held": each.mean(), "whole": v.whole_in.mean(),
                      "others": v.others_in.mean(), "too hopeful": v.hopeful.mean(),
                      "off by, if missed": v.outside[~v.whole_in].mean(), "typical truth": v.whole.median(),
                      "low": v.low.median(), "planned": v.planned.median(), "high": v.high.median()})


for what, v in ranges.groupby("what", sort=False):
    print(f"\n{what}")
    for by in (["people", "data"], "data", "people"):
        print(v.groupby(by)[list(v)].apply(held).round(2).to_string())
    print("all:", held(v).round(3).to_dict())
    if what == "power":
        print(f"all, within 3 points of the range: {(v.outside <= .03).mean():.1%}")


def range_chart(data="SRP042228_genes", people=20):
    """One line per pilot: the range of n it leaves open. The cohort where those of 20 people did worst."""
    v = ranges[(ranges.data == data) & (ranges.people == people) & (ranges.what == "n")].sort_values("planned")
    left, right, top, step, far = 24, 616, 104, 10, 60
    bottom, truth = top + step * len(v), v.whole.iloc[0]

    def x(n):
        return left + min(n, far) / far * (right - left)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="{bottom + 56}" viewBox="0 0 640 {bottom + 56}" '
           'font-family="system-ui,Segoe UI,sans-serif" font-size="13" fill="#666666">',
           f'<title>Ranges of {len(v)} pilots</title><rect width="640" height="{bottom + 56}" fill="#ffffff"/>',
           f'<text x="24" y="28" font-size="17" font-weight="600" fill="#191919">{v.whole_in.sum()} of {len(v)} pilots '
           'give a range that contains the true n</text>',
           '<path d="M24 50h22" stroke="#257de0" stroke-width="3"/><text x="54" y="54">Range contains the true n</text>'
           '<path d="M224 50h22" stroke="#f47230" stroke-width="3"/><text x="254" y="54">Range does not</text>'
           '<circle cx="376" cy="50" r="4" fill="#191919"/><text x="388" y="54">Planned n</text>']
    out += [f'<path d="M{x(n):.0f} {top - 8}V{bottom}" stroke="#e7e7e7"/>'
            f'<text x="{x(n):.0f}" y="{bottom + 20}" text-anchor="middle">{n}</text>' for n in range(0, far, 10)]
    out.append(f'<path d="M{x(truth):.1f} {top - 8}V{bottom}" stroke="#191919" stroke-width="1.5"/>'
               f'<text x="{x(truth):.0f}" y="{top - 14}" text-anchor="middle" fill="#191919">True n: {truth:.0f}</text>')
    for i, r in enumerate(v.itertuples()):
        y, colour = top + step * i + 5, "#257de0" if r.whole_in else "#f47230"
        out.append(f'<g><title>Planned {r.planned:.0f}, range {r.low:.0f} to {r.high:.0f}{" or more" * (r.high >= 1000)}</title><path d="M{x(r.low):.1f} {y}H{x(r.high):.1f}" '
                   f'stroke="{colour}" stroke-width="3" stroke-linecap="round"/><circle cx="{x(r.planned):.1f}" cy="{y}" '
                   'r="4" fill="#191919" stroke="#ffffff" stroke-width="1.5"/></g>')
    out.append(f'<text x="{(left + right) / 2}" y="{bottom + 44}" text-anchor="middle">Participants per group. '
               'Each line is one pilot of 20 participants</text></svg>')
    CHART.with_name("pilot-range.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


range_chart()
