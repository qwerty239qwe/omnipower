"""A plan in full sentences, for an application or a methods section."""

from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from math import isnan
from textwrap import fill

import numpy as np

from .comparison import ComparisonDesign
from .layers import number

WIDTH = 78
RATES = {"bh": ("false discovery rate", "Benjamini-Hochberg"), "by": ("false discovery rate", "Benjamini-Yekutieli"),
         "bonferroni": ("family-wise error rate", "Bonferroni"), "holm": ("family-wise error rate", "Holm")}
LABELS = {"mean": "average (mean)", "sd": "variation (sd)", "cv": "variation (cv)",
          "dispersion": "variation (dispersion)", "log_sd": "variation (log_sd)",
          "p": "proportion with the characteristic (p)",
          "maf": "allele frequency (maf)", "missing": "proportion of missing values (missing)",
          "absent": "proportion of non-carriers (absent)", "reads": "reads per participant",
          "cells": "cells per donor",
          "cell_dispersion": "variation between cells (cell_dispersion)"}
SCORE = {"heritability": "Heritability", "prevalence": "Prevalence", "odds_ratio": "Odds ratio per SD of the score",
         "odds_ratios": "Odds ratios per copy", "betas": "Effects per copy (betas)", "maf": "Allele frequencies (maf)",
         "variants": "Independent variants in the genome",
         "portability": "Proportion of r2 retained (portability)"}


def package_version():
    try:
        return version("omnipower")
    except PackageNotFoundError:
        return None


def percent(share):
    """Rounded, but never to a certainty."""
    return "over 99%" if share >= .995 else "under 1%" if share < .005 else f"{share:.0%}"


def level(alpha):
    return f"{100 * alpha:.3g}%" if alpha >= .001 else f"{alpha:.2g}"


def span(values):
    low, high = f"{min(values):.3g}", f"{max(values):.3g}"
    return low if low == high else f"{low} to {high}"


def typical(v):
    """One number for all features, or what they are like."""
    return number(v.flat[0]) if np.ptp(v) == 0 else (
        f"median {number(np.median(v))} ({number(v.min())} to {number(v.max())})")


def own(function):
    name = getattr(function, "__name__", "<lambda>")
    return "" if name == "<lambda>" else f" ({name})"


def origin(layer):
    return layer.source.name if layer.source else "pilot" if layer.pilot is not None or layer.learned else None


def numbers(layer):
    """What describes each feature, unless it makes no difference: effects on Normal data are in SDs."""
    shown = {} if layer.effect_name == "cohens_d" and layer.pilot is None else layer._shown()
    return shown if layer.reads is None else shown | {"reads": np.array([layer.reads])}


def typed(layer):
    """Did the user give a number for each feature, without saying from where?"""
    return origin(layer) is None and any(np.ptp(v) for v in numbers(layer).values())


def number_rows(layer, whose=""):
    for name, v in numbers(layer).items():
        yield whose + LABELS[name], typical(v) + layer.units.get(name, ""), (
            "chosen" if name in layer.chosen else origin(layer) or (
                "default" if name == "cell_dispersion" and (v == .5).all() else
                "chosen" if v.size == 1 else f"given, one per {layer.noun}" if np.ptp(v) else
                f"chosen, the same for every {layer.noun}"))


def plural(layer):
    return layer.noun + "s" * (layer.n_features > 1)


def where_from(layer):
    many = plural(layer)
    if layer.folds:
        sizes = [f"{v:,}" for v in np.atleast_1d(layer.given["gwas_n"])]
        return (f"The score is trained and tested in the same participants by {layer.folds}-fold cross-validation, "
                f"with {' cases and '.join(sizes)}{' controls' * layer.disease} for training; the test allows for "
                "this overlap.")
    if layer.noun == "score":
        return "None of them took part in the GWAS behind the score."
    if layer.source:
        s = layer.source
        return (f"The parameters of the {many} are taken from {s.name}, a public study of {s.tissue} from "
                f"{s.people} participants ({s.who}).")
    if origin(layer):
        who = "" if layer.residuals is None else (
            f" of {len(layer.residuals)} {'participants' if layer.between is None else 'pairs'}")
        return f"The parameters of the {many} are estimated from a pilot{who}."


def score_rows(score):
    given, what = score.given, "Liability" if score.disease else "Trait"
    explained = f"{what} explained by the score (r2)"
    if "r2" in given:
        yield explained, f"{100 * given['r2']:.2g}%", "chosen"
    for name, label in SCORE.items():
        if name in given and (name, given[name]) != ("portability", 1):
            v = given[name]
            yield label, f"{len(v)} variants" if isinstance(v, Mapping) else number(v), (
                "default" if (name, v) == ("variants", 60_000) else "chosen")
    if score.folds:
        yield "Cross-validation folds", f"{score.folds}", "chosen"
    if "gwas_n" in given:
        sizes = np.atleast_1d(given["gwas_n"])
        label = "Training participants" if score.folds else "GWAS" if len(sizes) > 1 else "GWAS participants"
        yield label + " (cases, controls)" * (len(sizes) > 1), (
            ", ".join(f"{v:,.0f}" for v in sizes)), "calculated" if score.folds else "chosen"
    if score.r2 is not None and score.r2 != given.get("r2"):
        yield explained + (" here" if "r2" in given else ""), f"{100 * score.r2:.2g}%", "calculated"


def using(r, tested, test):
    """The analysis, and the last rows of the table."""
    d = r.design
    side = "one-sided " * d.one_sided
    test = (f"a custom test{own(d.test)}" if d.test else
            f"a {side}{test}" if test.startswith(("t-", "paired t-")) else side + test)
    size, rate = f"{r.family_size:,} {tested}", level(d.alpha)
    if callable(d.correction):
        name, text = "error rate", (f"an error rate of {rate} (custom correction{own(d.correction)}, "
                                    f"{size} tested)")
    elif r.family_size == 1:
        name, text = "significance level", f"a significance level of {rate}"
    elif d.correction is None:
        name, text = "significance level", f"a significance level of {rate}, not corrected for testing {size}"
    else:
        name, correction = RATES[d.correction]
        text = f"a {name} of {rate} ({correction}, {size} tested)"
    return f"using {test} at {text}", [
        (name.capitalize(), rate + ", one-sided" * d.one_sided,
         "default" if not d.one_sided and d.alpha == .05 and (d.correction == "bh" or r.family_size == 1) else "chosen"),
        ("Dropout", level(d.dropout) if d.dropout else "0%", "chosen" if d.dropout else "default")]


def group_plan(r):
    """For groups and pairs: who, how many to recruit, what to find, how, and the table."""
    d, data = r.design, r.design.data
    noun, score = data.noun, data.noun == "score"
    unit = noun if d.sets is None else "gene set"
    differ, difference = ("change", "change") if d.paired else ("differ", "difference")
    first = "treated participants" if d.control_arm else "cases"
    if d.paired and not d.control_arm:
        who, recruit, per = f"{r.n:,} pairs with usable data", f"{r.n_recruited:,} pairs", "pairs"
    else:
        cases, controls = r.n_recruited.values()
        who = (f"{r.n:,} {first} and {r.n_controls:,} controls with usable data"
               + " from both visits" * d.control_arm)
        recruit = (f"{cases:,} {first}, besides the {r.n_controls:,} controls" if not controls else
                   f"{cases:,} of each ({2 * cases:,} in total)" if cases == controls else
                   f"{cases:,} {first} and {controls:,} controls ({cases + controls:,} in total)")
        per = "per group" if r.n == r.n_controls else first

    sizes = [r.effect] if r.effect is not None else list((d.named or {}).values())
    lower = len(sizes) == 1 and sizes[0] < data.no_effect
    text = span(np.abs(sizes) if lower else sizes) if sizes else ""
    by, one, short = {
        "fold change": (f"{text}-fold", f"a {text}-fold {difference}", f"{text}-fold"),
        "cohens d": (f"by {text} SDs", f"a {difference} of {text} SDs", f"{text} SDs"),
        "odds ratio": (f"by an odds ratio of {text}", f"an odds ratio of {text}", f"odds ratio {text}"),
    }[r.effect_name]
    by, one, short = (v + " (a decrease)" * lower for v in (by, one, short))
    by = f" {by}" if r.effect is not None else ""
    against = " compared with the controls" * d.control_arm
    if score:
        single, several = "showing that cases and controls differ in the score", ""
    elif r.family_size == 1 and d.sets is None:
        single, several = f"detecting {one}{against}", ""
    else:
        single = f"detecting the one {unit} that {differ}s{by}{against}"
        several = f"the {unit}s that {differ}{by}{against}"
        if d.sets is not None:
            within = f"in which {d.sets.part:.0%} of the {noun}s {differ}{by}{against}"
            single, several = f"detecting the one gene set {within}", f"the gene sets {within}"
    claims = [(r.power, several)] if d.n_changed else []
    text, last = using(r, f"{unit}s", d.test_name)

    rows = list(score_rows(data)) if score else []
    names = () if d.sets is None else d.sets.names
    if data.n_features > 1:
        rows.append((f"{noun}s {'tested' if d.sets is None else 'measured'}", f"{data.n_features:,}",
                     origin(data) or "chosen"))
    if names:
        rows.append(("gene sets tested", f"{len(names):,}", "chosen"))
    rows += number_rows(data)
    if d.paired:
        rows.append(("correlation within a person", typical(d.within if d.given_within is None else d.given_within),
                     "pilot" if d.given_within is None else "chosen"))
    if r.family_size > 1:
        named = [d.ids[i] for i in d.named or ()] if d.sets is None else [names[i] for i in d.sets.changed or ()]
        share = ", ".join(named) if 0 < len(named) <= 5 else f"{100 * d.n_changed / r.family_size:.2g}%"
        rows.append((f"{unit}s that {differ}", f"{d.n_changed:,}" + f" ({share})" * (d.n_changed > 0),
                     "default" if "changed_fraction" in d.defaults else "chosen"))
    if d.sets is not None and d.n_changed:
        rows.append((f"{noun}s that {differ} in each", f"{d.sets.part:.0%}",
                     "default" if "changed_in_set" in d.defaults else "chosen"))
    if sizes:
        rows.append((f"size of the {difference}", short,
                     "calculated" if score or r.solved_for == "effect" else "chosen"))
    return dict(who=who, recruit=recruit, per=per, claims=claims, single=single, using=text, rows=rows + last,
                nothing="No differences are planned", smallest=f"smallest {difference}", layers=[data])


def link_plan(r):
    """The same for links."""
    d, layers = r.design, [r.design.x, r.design.y]
    score, (a, b) = d.predicts, (v.noun for v in layers)
    between = f"between the two sets of {a}s" if a == b else f"between {a}s and {b}s"
    scale = {"underlying": " (before measurement noise)", "observed": " (as measured)"}.get(d.effect_scale, "")
    rhos = [r.effect] if r.effect is not None else [v for *_, v in d.pairs]
    name, unit = ("beta", " SDs per copy") if r.effect_name == "beta" else ("rho", "")
    size = f"{name} = {span(rhos)}{unit}" if rhos else ""
    of = f"of {size}{scale} " if r.effect is not None else ""
    if score:
        single = "showing that the score predicts the trait"
    elif r.family_size == 1:
        single = f"detecting {'an effect' if d.beta else 'a correlation'} of {size}{scale}"
    else:
        single = f"detecting the one link {of}{between}"
    claims = [(c.power, f"the links {of}{between}" if cutoff is None else
               f"the links with |rho| of at least {cutoff:g}{scale}")
              for cutoff, c in r.by_cutoff.items() if not isnan(c.power)]
    if None not in r.by_cutoff and r.family_size > 1 and claims:
        single = claims[0][1].replace("the links", "detecting the one link")
    test = ("linear regression on the score" if score else "linear regression on the number of copies" if d.genetic
            else "Spearman's correlation")
    text, last = using(r, "pairs", test)

    rows, small = [], min(layers, key=lambda v: v.n_features)
    for side, layer, reliability in zip("xy", layers, (d.rel_x, d.rel_y)):
        if layer.noun == "score":
            rows += score_rows(layer)
            continue
        if layer.n_features > 1:
            rows.append((f"{layer.noun}s measured" + f" ({side})" * (a == b), f"{layer.n_features:,}",
                         origin(layer) or "chosen"))
        whose = f"{side if a == b else plural(layer)}: "
        rows += number_rows(layer, whose)
        if (reliability < 1).any():
            rows.append((whose + "reliability", typical(reliability), "chosen"))
    if r.family_size > 1:
        named = [f"{d.x_ids[i]}-{d.y_ids[j]}" for i, j, _ in d.pairs or ()]
        partners = "default" if d.pairs is None and d.partners == 1 else "chosen"
        fraction = "default" if "partner_fraction" in d.defaults else "chosen"
        rows.append(("links", f"{d.n_links:,}" + f" ({', '.join(named)})" * (0 < len(named) <= 5),
                     partners if small.n_features == 1 else fraction))
        if d.pairs is None and small.n_features > 1:
            rows.append((f"links per linked {small.noun}", f"{d.partners:,}", partners))
        possible = d.x.n_features * d.y.n_features
        if r.family_size < possible:
            rows.append(("pairs tested", f"{r.family_size:,} of {possible:,}", "chosen"))
    if size and not score:
        rows.append(("strength of a link", size, "calculated" if r.solved_for == "effect" else "chosen"))
    both = "the score and the trait" if score else "measurements"
    return dict(who=f"{r.n:,} participants with both {both}", recruit=f"{r.n_recruited:,} participants",
                per="participants",
                claims=claims, single=single, using=text, rows=rows + last,
                nothing="No links are planned" if not d.n_links else
                f"No planned link has |rho| of at least {min(r.by_cutoff)}",
                smallest="weakest link", layers=layers)


def wrap(text):
    return fill(text, WIDTH, break_on_hyphens=False)


def table(rows):
    rows = [("Assumption", "Value", "Source")] + [(a[0].upper() + a[1:], b, c) for a, b, c in rows]
    first, second = (max(len(row[i]) for row in rows) for i in (0, 1))
    return "\n".join(f"{a:{first}}  {b:{second}}  {c}" for a, b, c in rows)


def summarize(r):
    plan = (group_plan if isinstance(r.design, ComparisonDesign) else link_plan)(r)
    who, claims, how = plan["who"], plan["claims"], plan["using"]
    recruit = (f"Allowing for {level(r.design.dropout)} dropout, we will recruit {plan['recruit']}."
               if r.design.dropout else "")
    one = sum(c.n_targets for c in r.by_cutoff.values()) == 1
    chance = f"probability (power) of {plan['single']} is"
    found = " and ".join(f"{percent(power)}{' (average power)' * (i == 0)} of {what}"
                         for i, (power, what) in enumerate(claims))
    if not claims:
        text = [f"The study includes {who}.", recruit, f"{plan['nothing']}, so power is not defined.",
                "" if r.fwer is None else f"The probability of any false finding is {percent(r.fwer)}, {how}."]
    elif r.solved_for == "n":
        text = [f"The study requires {who}.", recruit,
                f"The {chance} then {percent(claims[0][0])}, {how}." if one else
                f"Such a study is expected to detect {found}, {how}."]
    else:
        text = [f"In a study of {who}, the {chance} {percent(claims[0][0])}, {how}." if one else
                f"A study of {who} is expected to detect {found}, {how}.", recruit]
    if r.solved_for == "effect":
        text.append(f"This is the {plan['smallest']} that reaches this power.")
    text += map(where_from, plan["layers"])
    assumed = dict.fromkeys(plural(v) for v in plan["layers"] if not origin(v) and numbers(v) and not typed(v))
    if assumed:
        text.append(f"The parameters of the {' and '.join(assumed)} are assumed, not measured.")
    if r.power_range:
        low, high = r.n_range or r.power_range
        text.append("Given the size of the pilot, the " + (
            f"power could be {percent(low)} to {percent(high)}." if not r.n_range else
            f"number needed could be {low:,} {f'to {high:,}' if high else 'or more'} {plan['per']}."))
    by = f"omnipower {package_version() or ''}".strip()
    text.append(f"Estimated from {r.simulations:,} simulated studies with {by} (seed {r.seed})." if r.simulations else
                f"Calculated by formula with {by}.")
    sources = "\n".join(f"Data of {v.source.name}: {v.source.source} ({v.source.license})"
                        for v in plan["layers"] if v.source)
    notes = [*r.notes, *(f"state the source of the parameters of the {v.noun}s" for v in plan["layers"] if typed(v))]
    return "\n\n".join(filter(None, [
        wrap(" ".join(filter(None, text))), table(plan["rows"]), sources,
        *(wrap(f"Note: {note.rstrip('.')}.") for note in notes)]))
