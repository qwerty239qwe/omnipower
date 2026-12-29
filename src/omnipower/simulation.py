"""Simulate a study, analyse it, score it."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats
from scipy.special import stdtr, stdtrit

from .comparison import ComparisonDesign
from .layers import require
from .link_tests import ranks_p
from .population import products
from .questions import meets, read_p_values, valid_p
from .results import CutoffResult, Result

# 8 threads are 15-30% faster for groups with thousands of features, no faster for correlations,
# and need twice the memory.
WORKERS = min(4, os.cpu_count() or 1)
THREADS_FROM = 20_000  # see _work; in smaller studies threads cost more than they save


def _work(design, n):
    """Size of one simulated study: values measured, and tests if they are of pairs."""
    if isinstance(design, ComparisonDesign):
        return design.data.n_features * (n + design.controls(n)) * (2 if design.control_arm else 1)
    return n * (design.x.n_features + design.y.n_features) + design.family_size


def draw(design, n, data_rng, link_rng, count_rng=None):
    """One simulated study: x, y, and for every tested pair: is it null, its true
    correlation, and is it a link the user asked for."""
    population, effect, chosen = design.truth(link_rng)
    x, y = population.draw(n, data_rng)
    return (design.x.sample(x, count_rng), design.y.sample(y, count_rng), effect == 0, effect,
            chosen)


def _unit_ranks(v):
    # Most measurements have no ties, and then the order gives the ranks, faster than rankdata.
    order = v.argsort(0)
    ordered = np.take_along_axis(v, order, 0)
    tied = ~(ordered[1:] > ordered[:-1]).all(0)
    r = np.empty(v.shape)
    np.put_along_axis(r, order, np.arange(1.0, len(v) + 1)[:, None], 0)
    if tied.any():
        r[:, tied] = stats.rankdata(v[:, tied], axis=0)
    r -= r.mean(0)
    size = np.sqrt((r**2).sum(0))
    return r / np.where(size > 0, size, 1)     # a constant feature correlates with nothing


def _unit(v):
    varies = np.ptp(v, axis=0) > 0
    v = v - v.mean(0)
    return v / np.where(varies, np.sqrt((v**2).sum(0)), np.inf)


def pearson(x, y, tested, cap=1.0, corrected=False):
    """The same as the test of the slope in a linear regression of y on x. See spearman."""
    def p_value(r, n, pairs):
        r = np.clip(r, -1 + 1e-15, 1 - 1e-15)
        return 2 * stdtr(n - 2, -np.abs(r) * np.sqrt((n - 2) / (1 - r**2)))

    return _correlation_p(_unit(x), _unit(y), tested, cap, corrected, p_value)


def spearman(x, y, tested, cap=1.0, corrected=False):
    """Two-sided Spearman p-values. See link_tests.spearman_p.

    tested: x indices, y indices; None for every pair, x by x.
    cap: report p-values above this as 1, which saves computing them.
    corrected: do so for all that no correction of ours could accept at alpha = cap.
    """
    x, y = _unit_ranks(x), _unit_ranks(y)

    def p_value(r, n, pairs):
        i, j = np.divmod(pairs, y.shape[1]) if tested is None else np.asarray(tested)[:, pairs]
        return ranks_p(r, x, y, i, j)

    return _correlation_p(x, y, tested, cap, corrected, p_value)


def spearman_test(x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Correlate every feature of one table with every feature of another, with accurate p-values.

    Standard p-values (scipy, pandas) are too small in the extreme range that large panels require, and more so
    when many participants share a value such as zero or one. Plans use the same p-values as this function, so
    use it for the analysis of the real data as well.

    Args:
        x: Table with participants in rows and features in columns: a pandas table or numpy array, without
            missing values. At least 10 participants.
        y: Table of the same participants in the same order. If both are pandas tables, their row names must
            match.

    Returns:
        Two tables, with the features of `x` in rows and those of `y` in columns: Spearman's rho, and the
        two-sided p-values, not adjusted for multiple testing.

    Raises:
        ValueError: If the tables list different participants, there are fewer than 10, or values are missing.

    Examples:
        >>> import numpy as np
        >>> import omnipower as op
        >>> rng = np.random.default_rng(0)
        >>> microbes, metabolites = rng.normal(size=(40, 3)), rng.normal(size=(40, 2))
        >>> metabolites[:, 1] += 2 * microbes[:, 0]
        >>> rho, p = op.spearman_test(microbes, metabolites)
        >>> rho.shape, bool(p[0, 1] < 0.001)
        ((3, 2), True)
    """
    names = [list(v.index) for v in (x, y) if hasattr(v, "index") and not callable(v.index)]
    if len(names) == 2:
        require(names[0] == names[1], "x and y list different participants, or the same ones in a different "
                                      "order; use y.loc[x.index], or x.to_numpy() if the row names are not "
                                      "IDs")
        require(len(set(names[0])) == len(names[0]), "x and y list a participant more than once")
    x, y = (np.asarray(v, float) for v in (x, y))
    x, y = (v[:, None] if v.ndim == 1 else v for v in (x, y))
    require(x.ndim == y.ndim == 2 and len(x) == len(y), "x and y must be tables of the same participants")
    require(len(x) >= 10, "spearman_test requires at least 10 participants; for fewer use an exact "
                          "permutation test, scipy.stats.permutation_test")
    require(np.isfinite(x).all() and np.isfinite(y).all(), "x and y must have no missing values")
    shape = x.shape[1], y.shape[1]
    return _unit_ranks(x).T @ _unit_ranks(y), spearman(x, y, None).reshape(shape)


def _correlation_p(x, y, tested, cap, corrected, p_value):
    n = len(x)

    def enough(p):      # the weakest correlation with this p-value; ranks need a stronger one
        t = -stdtrit(n - 2, p / 2)
        return t / np.sqrt(n - 2 + t**2) - 1e-9

    r = (x.T @ y).ravel() if tested is None else products(x, y, *tested)
    p = np.ones(len(r))
    weakest = enough(cap)
    keep = np.flatnonzero((r >= weakest) | (r <= -weakest))
    if corrected and len(keep):
        # If k are below alpha, BH accepts at most those below alpha * k / tests, others fewer.
        keep = keep[np.abs(r[keep]) >= enough(cap * len(keep) / len(r))]
    p[keep] = p_value(r[keep], n, keep)
    return p


def run_test(design, x, y, cap=1.0, corrected=False):
    """P-values of the design's test, one per tested pair. cap, corrected: see spearman."""
    if design.test is None:
        x, y = *design.x.fill(x), *design.y.fill(y)
        tested = None if design.whole else design.tested
        if design.one_sided:        # only for a score and a trait, whose correlation should be positive
            p = pearson(x, y, tested)
            return np.where(((x - x.mean(0)) * y).sum(0) > 0, p / 2, 1 - p / 2)
        if design.linear:
            return pearson(x, design.y.for_test(y), tested, cap, corrected)
        return spearman(x, y, tested, cap, corrected)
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
        hits = int((rejected & target).sum())
        targets[cutoff] = (n, hits / n, hits > 0) if n else (0, np.nan, np.nan)
    return {"fdp": false / max(int(rejected.sum()), 1), "any_false": false > 0,
            "any_rejection": bool(rejected.any()), "targets": targets}


def _interval(values):
    """95% interval for a mean over replicates, all between 0 and 1."""
    mean, b = values.mean(), len(values)
    if np.isin(values, (0, 1)).all() or np.ptp(values) == 0:
        # Wilson interval: remains valid when every replicate gives the same answer, and is
        # never too narrow, since 0-1 values vary the most.
        centre = (mean + 1.96**2 / (2 * b)) / (1 + 1.96**2 / b)
        half = 1.96 / (1 + 1.96**2 / b) * np.sqrt(mean * (1 - mean) / b + 1.96**2 / (4 * b**2))
    else:
        centre, half = mean, 1.96 * values.std(ddof=1) / np.sqrt(b)
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


def _clear(power, target):
    """Is it beyond doubt on which side of the target the mean of these scores will end up?

    Bernstein's bound for scores between 0 and 1: wrong about once in 3,000 looks at worst, and
    then only for a study whose power is close to the target.
    """
    power = power[~np.isnan(power)]
    b = len(power)
    return b > 1 and abs(power.mean() - target) > 4 * power.std(ddof=1) / np.sqrt(b) + 5.3 / b


def simulate(design, n, cutoffs, simulations, seed, confirm=False, target=None):
    """Run the study `simulations` times. confirm=True uses separate random numbers.

    target: stop early, after 100, 200, 400... studies, once the power is clearly above or below.
    """
    planned, design, people = design.at_size(n)
    # A user's correction may need every p-value; ours never reject above alpha.
    cap = 1.0 if callable(design.correction) else design.alpha

    def replicate(b):
        # Separate streams for people, placement of links, and counting noise.
        rngs = [np.random.default_rng([seed, int(confirm), purpose, n, b]) for purpose in range(3)]
        if isinstance(design, ComparisonDesign):
            cases, controls, null, effect, chosen = design.draw(people, *rngs)
            p = design.p_values(cases, controls)
        else:
            x, y, null, effect, chosen = draw(design, people, *rngs)
            p = run_test(design, x, y, cap, isinstance(design.correction, str))
        rejected = reject(p, design.alpha, design.correction)
        return score(rejected, null, effect, cutoffs, chosen), null.any(), null.all()

    # Each replicate has its own random numbers, so the order they run in is irrelevant.
    # User functions stay on this thread: they may not be safe to run side by side.
    threads = (_work(design, people) >= THREADS_FROM and design.test is None
               and not callable(design.correction))
    done, stop = [], simulations if target is None else min(100, simulations)
    with ThreadPoolExecutor(WORKERS) if threads else nullcontext() as pool:
        while True:
            done += (pool.map if threads else map)(replicate, range(len(done), stop))
            if stop == simulations or _clear(np.array([s["targets"][cutoffs[0]][1] for s, *_ in done]), target):
                break
            stop = min(2 * stop, simulations)
    simulations = len(done)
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
        notes += (f"{what}, more than the target of {design.alpha:.0%}: the test is too lenient for this "
                  "study, regardless of its power",)
    replicates = {f"power {c}": [s["targets"][c][1] for s in scores] for c in cutoffs} | {
        k: [s[k] for s in scores] for k in ("fdp", "any_false", "any_rejection")}
    return Result(**planned.summary(n), method="simulation", simulations=simulations, fdr=fdr,
                  seed=int(seed), confirming=confirm, replicates=replicates, design=planned,
                  fdr_ci=fdr_ci, fwer=fwer, p_any_rejection=float(column("any_rejection").mean()),
                  by_cutoff=by_cutoff, unavailable=unavailable, notes=notes)
