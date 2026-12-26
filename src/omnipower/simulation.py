"""Simulate a study, analyse it, score it."""

import os
from concurrent.futures import ThreadPoolExecutor
from math import lgamma, log

import numpy as np
from scipy import stats
from scipy.special import stdtr

from .comparison import ComparisonDesign
from .layers import require
from .questions import meets, read_p_values, valid_p
from .results import CutoffResult, Result

# ponytail: fixed small pool; more than 4 threads was no faster on a 268 x 266 panel.
WORKERS = min(4, os.cpu_count() or 1)
THREADS_FROM = 20_000  # tested pairs; on smaller panels threads cost more than they save


def draw(design, n, data_rng, link_rng, count_rng=None):
    """One simulated study: x, y, and for every tested pair: is it null, its true
    correlation, and is it a link the user asked for."""
    population, effect, chosen = design.truth(link_rng)
    x, y = population.draw(n, data_rng)
    effect = effect[design.tested]
    return (design.x.sample(x, count_rng), design.y.sample(y, count_rng), effect == 0, effect,
            chosen[design.tested])


def _unit_ranks(v):
    r = stats.rankdata(v, axis=0)
    r -= r.mean(0)
    size = np.sqrt((r**2).sum(0))
    return r / np.where(size > 0, size, 1)     # a constant feature correlates with nothing


def _unit(v):
    varies = np.ptp(v, axis=0) > 0
    v = v - v.mean(0)
    return v / np.where(varies, np.sqrt((v**2).sum(0)), np.inf)


def pearson(x, y, tested, cap=1.0):
    """The same as the test of the slope in a linear regression of y on x."""
    return _correlation_p(_unit(x), _unit(y), tested, cap)


def spearman(x, y, tested, cap=1.0):
    """Two-sided Spearman p-values by the t approximation, as scipy and R's exact=FALSE.

    cap: report p-values above this as 1, which saves computing them.
    """
    # A perfect match gives p = 0; no ordering of n is rarer than 2 / n!.
    return np.maximum(_correlation_p(_unit_ranks(x), _unit_ranks(y), tested, cap),
                      np.exp(log(2) - lgamma(len(x) + 1)))


def _correlation_p(x, y, tested, cap):
    n = len(x)
    r = (x.T @ y)[tested]
    p = np.ones(len(r))
    t = stats.t.isf(cap / 2, n - 2)
    keep = np.flatnonzero(np.abs(r) >= t / np.sqrt(n - 2 + t**2) - 1e-9)
    r = np.clip(r[keep], -1 + 1e-15, 1 - 1e-15)
    p[keep] = 2 * stdtr(n - 2, -np.abs(r) * np.sqrt((n - 2) / (1 - r**2)))
    return p


def run_test(design, x, y, cap=1.0):
    """P-values of the design's test, one per tested pair. cap: see spearman."""
    if design.test is None:
        x, y = *design.x.fill(x), *design.y.fill(y)
        if design.genetic:
            return pearson(x, design.y.for_test(y), design.tested, cap)
        return spearman(x, y, design.tested, cap)
    return read_p_values(design.test(dict(zip(design.x_ids, x.T)), dict(zip(design.y_ids, y.T)),
                                     design.tested_ids), design.tested_ids, "pair")


def reject(p, alpha, correction):
    """Which tests are significant after correcting the whole family."""
    if callable(correction):
        adjusted = np.asarray(correction(p.copy()))
        require(adjusted.dtype != bool,
                "the correction function must return adjusted p-values, not True/False")
        adjusted = adjusted.astype(float)
        require(adjusted.shape == p.shape and valid_p(adjusted),
                "the correction function must return one adjusted p-value in [0, 1] per test")
        return adjusted <= alpha
    m, rejected = len(p), p <= alpha
    if correction is None:
        return rejected
    if correction == "bonferroni":
        return p * m <= alpha
    # Both kinds below reject the smallest p-values, and never one above alpha.
    order = np.flatnonzero(rejected)
    order = order[np.argsort(p[order])]
    i = np.arange(1, len(order) + 1)
    if correction == "holm":
        failed = np.flatnonzero(p[order] * (m + 1 - i) > alpha)
        count = failed[0] if len(failed) else len(order)
    else:
        scale = np.sum(1 / np.arange(1, m + 1)) if correction == "by" else 1
        passed = np.flatnonzero(p[order] * (m / i) * scale <= alpha)
        count = passed[-1] + 1 if len(passed) else 0
    rejected[order[count:]] = False
    return rejected


def score(rejected, null, effect, cutoffs, chosen=None):
    """Compare one study's findings with the truth.

    Cutoff None: the links the user chose (default: every true link).
    """
    require(rejected.shape == null.shape == effect.shape, "one decision per test is needed")
    false = int((rejected & null).sum())
    targets = {}
    for cutoff in cutoffs:
        target = chosen if cutoff is None and chosen is not None else ~null & meets(effect, cutoff)
        n = int(target.sum())
        hits = int(rejected[target].sum())
        targets[cutoff] = (n, hits / n, hits > 0) if n else (0, np.nan, np.nan)
    return {"fdp": false / max(int(rejected.sum()), 1), "any_false": false > 0,
            "any_rejection": bool(rejected.any()), "targets": targets}


def _interval(values):
    """95% interval for a mean over replicates, all between 0 and 1."""
    mean, b = values.mean(), len(values)
    if np.isin(values, (0, 1)).all() or np.ptp(values) == 0:
        # Wilson: stays honest when every replicate gives the same answer, and is
        # never too narrow, since 0-1 values vary the most.
        centre = (mean + 1.96**2 / (2 * b)) / (1 + 1.96**2 / b)
        half = 1.96 / (1 + 1.96**2 / b) * np.sqrt(mean * (1 - mean) / b + 1.96**2 / (4 * b**2))
    else:
        centre, half = mean, 1.96 * values.std(ddof=1) / np.sqrt(b)
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


def simulate(design, n, cutoffs, simulations, seed, confirm=False):
    """Run the study `simulations` times. confirm=True uses separate random numbers."""
    # A user's correction may need every p-value; ours never reject above alpha.
    cap = 1.0 if callable(design.correction) else design.alpha

    def replicate(b):
        # Separate streams for people, placement of links, and counting noise.
        rngs = [np.random.default_rng([seed, int(confirm), purpose, n, b]) for purpose in range(3)]
        if isinstance(design, ComparisonDesign):
            cases, controls, null, effect, chosen = design.draw(n, *rngs)
            p = design.p_values(cases, controls)
        else:
            x, y, null, effect, chosen = draw(design, n, *rngs)
            p = run_test(design, x, y, cap)
        rejected = reject(p, design.alpha, design.correction)
        return score(rejected, null, effect, cutoffs, chosen), null.any(), null.all()

    # Each replicate has its own random numbers, so the order they run in is irrelevant.
    # User functions stay on this thread: they may not be safe to run side by side.
    enough = 1_000 if isinstance(design, ComparisonDesign) else THREADS_FROM
    if (design.family_size >= enough and design.test is None
            and not callable(design.correction)):
        with ThreadPoolExecutor(WORKERS) as pool:
            done = list(pool.map(replicate, range(simulations)))
    else:
        done = [replicate(b) for b in range(simulations)]
    scores = [s for s, *_ in done]
    has_nulls, all_null = any(h for _, h, _ in done), all(h for *_, h in done)

    def column(key):
        return np.array([s[key] for s in scores], float)

    by_cutoff = {}
    for cutoff in cutoffs:
        # Neighbours of a randomly placed link differ, so the number of targets can too.
        k, found, any_found = np.array([s["targets"][cutoff] for s in scores], float).T
        found, any_found = found[k > 0], any_found[k > 0]
        k = int(k[0]) if (k == k[0]).all() else round(float(k.mean()), 1)
        by_cutoff[cutoff] = (CutoffResult(float(found.mean()), _interval(found),
                                          float(any_found.mean()), k) if len(found)
                             else CutoffResult(float("nan"), None, None, 0))
    unavailable = {}
    fdr = fdr_ci = fwer = None
    if has_nulls:
        fdp = column("fdp")
        fdr, fdr_ci, fwer = float(fdp.mean()), _interval(fdp), float(column("any_false").mean())
    else:
        unavailable = dict.fromkeys(("fdr", "fdr_ci", "fwer"), "every feature truly differs"
                                    if isinstance(design, ComparisonDesign)
                                    else "every tested pair is truly linked")
    notes = design.notes
    if fdr_ci and design.correction in ("bh", "by") and fdr_ci[0] > design.alpha:
        what = (f"{fdr:.0%} of studies would report a false finding" if all_null else
                f"on average {fdr:.0%} of a study's findings would be false")
        notes += (f"{what}, more than the {design.alpha:.0%} aimed for: the test is too lenient "
                  "for a study like this, whatever its power",)
    return Result(**design.summary(n), method="simulation", simulations=simulations, fdr=fdr,
                  fdr_ci=fdr_ci, fwer=fwer, p_any_rejection=float(column("any_rejection").mean()),
                  by_cutoff=by_cutoff, unavailable=unavailable, notes=notes)
