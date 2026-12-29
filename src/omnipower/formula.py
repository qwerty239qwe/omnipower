"""Power by formula, one test at a time."""

import numpy as np
from scipy.stats import binom, gamma, nbinom, nct, norm, t

from .comparison import FISHER_LIMIT, ComparisonDesign
from .group_tests import fisher_power
from .layers import Counts, LogNormal, require
from .link_tests import weakest_rho
from .questions import meets, rank
from .results import CutoffResult, Result


def spearman_power(rho_s, n, alpha):
    """Power of one two-sided test. Fisher z, with variance (1 + rho**2 / 2) / (n - 3)."""
    rho_s = np.clip(rho_s, -1 + 1e-12, 1 - 1e-12)
    with np.errstate(divide="ignore"):      # infinite if n people cannot give so small a p-value
        z = np.arctanh(weakest_rho(alpha, n))
    se = np.sqrt((1 + rho_s**2 / 2) / (n - 3))
    centre = np.arctanh(rho_s)
    return norm.sf((z - centre) / se) + norm.cdf((-z - centre) / se)


def _t_power(critical, df, size, tails):
    """Power of a t-test for an effect in the expected direction."""
    # The wrong-direction tail is nan when too small to compute.
    wrong = np.nan_to_num(nct.cdf(-critical, df, size)) if tails == 2 else 0
    return nct.sf(critical, df, size) + wrong


def t_power(gap, var_a, var_b, n, m, alpha, tails=2):
    """Power of the equal-variance t-test, whose groups may in truth differ in variance."""
    df = n + m - 2
    se = np.sqrt(var_a / n + var_b / m)
    pooled = np.sqrt(((n - 1) * var_a + (m - 1) * var_b) / df * (1 / n + 1 / m))
    return _t_power(t.isf(alpha / tails, df) * pooled / se, df, abs(gap) / se, tails)


def paired_power(gap, sd, n, alpha):
    """Power of the paired t-test; sd is that of one person's change."""
    critical, size = t.isf(alpha / 2, n - 1), abs(gap) / sd * np.sqrt(n)
    return _t_power(critical, n - 1, size, 2)


def _log_count(mean, dispersion):
    """Mean and variance of log(count + 0.5)."""
    if mean > 20_000 and dispersion < 0.01:     # nearly normal, so the usual approximation is
        variance = 1 / mean + dispersion        # accurate, and the sum below would be huge
        return np.log(mean) - variance / 2, variance
    # From 20,000 on counting adds nothing to such a dispersion: larger means only shift the log.
    scale = max(1, mean / 20_000)
    law = nbinom(1 / dispersion, 1 / (1 + dispersion * mean / scale))
    k = np.arange(law.ppf(1 - 1e-12) + 1)
    weight, logs = law.pmf(k), np.log(k + 0.5)
    centre = weight @ logs
    return centre + np.log(scale), weight @ (logs - centre)**2


def _group_power(data, i, effect, n, m, alpha, within, arms, tails):
    """Power for feature i, changed by effect."""
    if isinstance(data, Counts):
        mean, dispersion = data.mean[i], data.dispersion[i]
        a, var_a = _log_count(mean * effect, dispersion)
        b, var_b = _log_count(mean, dispersion)
        return t_power(a - b, var_a, var_b, n, m, alpha)
    if isinstance(data, LogNormal):
        effect = np.log(effect) / np.sqrt(np.log1p(data.cv[i]**2))
    if arms:
        change = 2 * (1 - within[i])
        return t_power(effect, change, change, n, m, alpha)
    if within is not None:
        return paired_power(effect, np.sqrt(2 * (1 - within[i])), n, alpha)
    return t_power(effect, *data.variances(effect), n, m, alpha, tails)


def comparison_power(design, n):
    """Power for each feature the user named; or for each feature, as any may be the changed one."""
    data, m, tests = design.data, design.controls(n), design.family_size
    alpha = design.alpha / (tests if design.correction == "bonferroni" else 1)
    if design.exact:
        require(max(n, m) <= FISHER_LIMIT, f"the exact formula is limited to {FISHER_LIMIT} per group; use "
                                           'method="simulation"')
        known = {"p": data.p}
    else:
        require(not design.moderate, "no formula for limma's moderated t-test, used when features differ in "
                                     'variation; use method="simulation"')
        require(data.pilot is None, "no formula for pilot data, whose variation is uncertain; use "
                                    'method="simulation"')
        require(not (design.paired and data.counts),
                'no formula for paired counts; use method="simulation"')
        known = {k: getattr(data, k) for k in ("cv", "mean", "dispersion") if hasattr(data, k)}
        require(getattr(data, "log_var", None) is None,
                'no formula for log-normal counts; use method="simulation"')
        if design.paired:
            known["within"] = design.within
    features = design.named or dict.fromkeys(
        range(tests), data.no_effect if design.effect is None else design.effect)
    if data.counts:
        lowest = min(data.mean[i] * min(1, e) for i, e in features.items())
        require(lowest >= 3 - 1e-9 and data.dispersion.max() <= 1.5 and min(n, m) >= 5,
                "the formula for counts requires an average count of at least 3 in both groups, dispersion "
                'up to 1.5 and at least 5 participants per group; use method="simulation"')
    done, power = {}, []
    for i, effect in features.items():      # equal features need computing only once
        key = (*(float(v[i]) for v in known.values()), effect)
        if key not in done:
            if design.exact:
                done[key] = float(fisher_power(n, m, data.share(effect)[i], data.p[i], alpha))
            else:
                done[key] = float(_group_power(data, i, effect, n, m, alpha, known.get("within"),
                                               design.control_arm, design.tails))
        power.append(done[key])
    return np.array(power)


def _genotype_spreads(maf, n):
    """How far the genotypes of n people may lie apart: values of their sum of squares around the
    mean, as a share of n * 2 * maf * (1 - maf), and the chance of each. Rest: nobody differs."""
    one, two = 2 * maf * (1 - maf), maf**2
    if n * one > 50:        # nearly normal, so three points will do
        sd = np.sqrt((1 / one - 1) / n)
        return (n - 1) / n + np.sqrt(3) * sd * np.array([-1, 0, 1]), np.array([1, 4, 1]) / 6
    h = np.arange(binom.isf(1e-12, n, one) + 1)[:, None]    # people with one copy, with two
    j = np.arange(binom.isf(1e-12, n, two) + 1)
    chance = binom.pmf(h, n, one) * binom.pmf(j, n - h, two / (1 - one))
    spread = np.sqrt(np.maximum(0, h + 4 * j - (h + 2 * j)**2 / n) / (n * one))
    use = (chance > 0) & (spread > 1e-9)
    chance, spread = chance[use], spread[use]
    bins = (spread / spread.max() * 200).astype(int)        # as good as thousands of values
    total = np.bincount(bins, chance)
    some = total > 0
    return (np.bincount(bins, chance * spread)[some] / total[some])**2, total[some]


def slope_power(r, maf, n, alpha, tails=2):
    """Power of the slope test in a linear regression on genotypes, averaged over those that n
    people may turn out to have: with a rare allele, perhaps none at all."""
    # Takes about 1 ms per distinct maf, so 100,000s of variants should share maf values.
    r = np.minimum(np.abs(r), 1 - 1e-12)
    unique, back = np.unique(np.c_[maf, r], axis=0, return_inverse=True)
    critical, power, last = t.isf(alpha / tails, n - 2), [], None
    for f, own in unique:
        if f != last:
            (share, chance), last = _genotype_spreads(f, n), f
        size = own * np.sqrt(n * share / (1 - own**2))
        power.append(chance @ _t_power(critical, n - 2, size, tails))
    return np.array(power)[back.ravel()]


def score_power(r, copies, n, alpha, tails=2):
    """The same for a polygenic score: normal, or made of a few variants, see scores._Copies."""
    if copies is not None and len(copies.weights) == 1:
        return slope_power(r, np.minimum(copies.controls, 1 - copies.controls).repeat(len(r)), n, alpha, tails)
    r = np.minimum(np.abs(r), 1 - 1e-12)[..., None]
    # The variance of the score among n people varies like a gamma, here cut into 200 equal parts.
    # For a normal score that is exact.
    uneven = 2 / (n - 1) + (0 if copies is None else copies.kurtosis / n)
    share = gamma.ppf((np.arange(200) + 0.5) / 200, 1 / uneven, scale=uneven) * (n - 1) / n
    critical, size = t.isf(alpha / tails, n - 2), r * np.sqrt(n * share / (1 - r**2))
    return _t_power(critical, n - 2, size, tails).mean(-1)


def _any_finding(design, n, alpha):
    """Chance that the only test is significant, when it is not one of the links asked for."""
    i, j = design.tested
    r = design._fixed_truth[0].correlation(i, j)        # above 0 for a neighbour of a link
    if design.genetic:      # below alpha: with a rare allele there may be nothing to test
        return float(slope_power(r, design.x.maf[i], n, alpha)[0])
    return float(spearman_power(rank(r), n, alpha)[0]) if r.any() else alpha


def formula_power(design, n, cutoffs):
    planned, design, people = design.at_size(n)
    m = design.family_size
    groups = isinstance(design, ComparisonDesign)
    require(not groups or design.sets is None, 'no formula for gene sets; use method="simulation"')
    require(not any(np.any(getattr(v, "missing", 0)) for v in
                    ([design.data] if groups else [design.x, design.y])),
            'no formula for layers with missing values; use method="simulation"')
    if not groups:
        require(not (design.x.counts or design.y.counts),
                'no formula for counts; use method="simulation"')
        require(cutoffs == (None,) or (design.x.factor is None and design.y.factor is None),
                'no formula for cutoffs with pilot layers; use method="simulation"')
    require(design.test is None, 'no formula for a custom test; use method="simulation"')
    require(design.correction in (None, "bonferroni")
            or (m == 1 and not callable(design.correction)),
            f'no formula for this correction with {m} tests; use method="simulation"')
    alpha = design.alpha / (m if design.correction == "bonferroni" else 1)

    if groups:
        power = comparison_power(design, people)
        rho = np.ones(len(power) if design.n_changed else 0)    # all of them are targets
    elif design.pairs is None:
        # Any pair may be the linked one, all equally likely.
        i, j = design.tested
        rho = np.full(m, design.rho) if design.beta is None else design.beta * design.x.scale[i]
    else:
        tested = set(zip(*design.tested))
        links = [p for p in design.pairs if p[:2] in tested]
        i, j, rho = (np.array(v) for v in zip(*links)) if links else (np.zeros(0, int),) * 3
    if not groups:
        r = design.observed_r(i, j, rho)
        power = (slope_power(r, design.x.maf[i], people, alpha) if design.genetic
                 else score_power(r, design.x.copies, people, alpha, design.tails) if design.linear
                 else spearman_power(rank(r), people, alpha))

    by_cutoff = {}
    for cutoff in cutoffs:
        k = design.n_targets(cutoff)
        chosen = power[:len(rho)][meets(rho, cutoff)]
        mean = float(chosen.mean()) if k else float("nan")
        by_cutoff[cutoff] = CutoffResult(mean, None, mean if k == 1 else None, k)
    unavailable = {k: "not available from the formula; use simulation"
                   for k in ("fdr", "fdr_ci", "fwer", "power_ci")}
    if any(c.p_any_target is None for c in by_cutoff.values()):
        unavailable["p_any_target"] = "available from the formula only for a single target"
    p_any = None
    if m == 1:
        p_any = float(power[0]) if len(power) else _any_finding(design, people, alpha)
    else:
        unavailable["p_any_rejection"] = "available from the formula only for a single test"
    return Result(**planned.summary(n), design=planned, method="formula", simulations=None, fdr=None, fdr_ci=None,
                  fwer=None, p_any_rejection=p_any, by_cutoff=by_cutoff, unavailable=unavailable, notes=planned.notes)
