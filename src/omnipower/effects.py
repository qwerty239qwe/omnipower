"""Effects taken from a study that picked them for being significant."""

from collections.abc import Mapping
from numbers import Real

import numpy as np
from scipy.stats import norm

from .layers import require

RATIOS = ("fold_change", "fold_changes", "odds_ratio", "odds_ratios")
CORRELATIONS = ("rho", "pairs")
NAMES = ("beta", "betas", "cohens_d", "cohens_ds", *CORRELATIONS, *RATIOS)


def _remaining(p, cutoff):
    """The share of an effect that is left. Averages the true z-scores that could have given this
    one, knowing that it would not have been reported above the cutoff."""
    z, needed = norm.isf(max(p, 1e-300) / 2), norm.isf(cutoff / 2)
    true = np.arange(-needed - 8, z + 8, 0.01)
    reported = np.logaddexp(norm.logsf(needed - true), norm.logcdf(-needed - true))
    weight = norm.logpdf(z - true) - reported
    return np.average(true, weights=np.exp(weight - weight.max())) / z


def shrink_effects(*, p_values, cutoff, **effect):
    """Correct effects that were reported because they were significant.

    Such effects are too large on average, most of all those that only just made it, and a plan
    built on them is too small. Give the effect under the name that the plan uses, one number or a
    dict, and get the same back, e.g.

        betas = shrink_effects(betas={("rs1", "IL6"): 0.5}, p_values={("rs1", "IL6"): 1e-9},
                               cutoff=5e-8)

    Take it as a second opinion, and plan with both the effects as reported and these: it tends to
    help when the study had little power for the effects it found, and to shrink too much when it had
    plenty. How many things were significant hints at that but cannot settle it. It corrects for the
    cutoff only, not for picking the best of several variants, models or time points as well.

    p_values: from the study that the effects are from, not adjusted for multiple testing.
    cutoff: the largest such p-value it would have reported: 0.05 / tests for Bonferroni; for a
    false discovery rate, roughly the largest p-value among its findings.
    """
    require(len(effect) == 1 and next(iter(effect)) in NAMES,
            f"give the effects as one of {', '.join(NAMES)}")
    (name, given), = effect.items()
    several = isinstance(given, Mapping)
    require(several == isinstance(p_values, Mapping)
            and (not several or set(given) == set(p_values)),
            f"{name} and p_values must be two numbers, or two dicts with the same keys")
    require(isinstance(cutoff, Real) and 0 < cutoff < 1, "cutoff must be between 0 and 1")

    def shrink(value, p):
        require(isinstance(p, Real) and 0 <= p <= 1, f"p_values must be from 0 to 1, got {p!r}")
        require(p <= cutoff, f"a p-value of {p:g} is above the cutoff of {cutoff:g}, so this effect "
                             "would not have been picked")
        require(isinstance(value, Real) and np.isfinite(value), f"{name} must be numbers, got {value!r}")
        there, back = lambda v: v, lambda v: v
        if name in RATIOS:
            require(value > 0, f"{name} must be above 0")
            there, back = np.log, np.exp
        elif name in CORRELATIONS:
            require(abs(value) < 1, f"{name} must be between -1 and 1")
            there, back = np.arctanh, np.tanh
        return float(back(there(value) * _remaining(p, cutoff)))

    if several:
        return {key: shrink(value, p_values[key]) for key, value in given.items()}
    return shrink(given, p_values)
