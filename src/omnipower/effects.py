"""Effects taken from a study that picked them for being significant."""

from collections.abc import Mapping
from numbers import Real
from typing import Any

import numpy as np
from scipy.stats import norm

from .layers import require

RATIOS = ("fold_change", "fold_changes", "odds_ratio", "odds_ratios")
CORRELATIONS = ("rho", "pairs")


def _remaining(p, cutoff):
    """The share of an effect that is left. Averages the true z-scores that could have given this
    one, knowing that it would not have been reported above the cutoff."""
    z, needed = norm.isf(max(p, 1e-300) / 2), norm.isf(cutoff / 2)
    true = np.arange(-needed - 8, z + 8, 0.01)
    reported = np.logaddexp(norm.logsf(needed - true), norm.logcdf(-needed - true))
    weight = norm.logpdf(z - true) - reported
    return np.average(true, weights=np.exp(weight - weight.max())) / z


def shrink_effects(
        *, p_values: float | Mapping[Any, float], cutoff: float,
        cohens_d: float | None = None, cohens_ds: Mapping[str, float] | None = None,
        fold_change: float | None = None, fold_changes: Mapping[str, float] | None = None,
        odds_ratio: float | None = None, odds_ratios: Mapping[str, float] | None = None,
        rho: float | None = None, pairs: Mapping[tuple[str, str], float] | None = None,
        beta: float | None = None, betas: Mapping[tuple[str, str], float] | None = None,
) -> Any:
    """Correct effects that were reported because they were significant.

    Such effects are too large on average, most of all those that only just made it, and a plan built on
    them is too small. Give the effect under the name that your plan uses, and get the same back.

    Take it as a second opinion, and plan with the effects as reported as well. It tends to help when the
    study had little power for the effects it found, and to shrink too much when it had plenty. How many
    things were significant hints at that but cannot settle it. It corrects for the cutoff only, not for
    picking the best of several variants, models or time points as well.

    Args:
        p_values: P-values of these effects in the study that reported them, not adjusted for multiple
            testing: one number, or a dict with the same keys as the effects.
        cutoff: The largest such p-value that it would have reported. With Bonferroni 0.05 / number of
            tests; with a false discovery rate roughly the largest p-value among its findings.
        cohens_d: One difference in SDs.
        cohens_ds: Several: `{"memory": 0.5}`.
        fold_change: One ratio of cases to controls. From a log2 fold change use `2**log2_fold_change`.
        fold_changes: Several: `{"IL6": 1.5}`.
        odds_ratio: One odds ratio.
        odds_ratios: Several: `{"TP53": 3}`.
        rho: One correlation.
        pairs: Several: `{("IL6", "lactate"): 0.5}`.
        beta: One change per copy of an allele, in SDs.
        betas: Several: `{("rs1", "IL6"): 0.4}`.

    Returns:
        The corrected effect as a number, or a dict of them if you gave a dict.

    Raises:
        ValueError: If you give no effect or several kinds, or a p-value is above the cutoff.

    Examples:
        >>> import omnipower as op
        >>> round(op.shrink_effects(fold_change=2, p_values=0.01, cutoff=0.05), 2)
        1.62
        >>> betas = op.shrink_effects(betas={("rs1", "IL6"): 0.5}, p_values={("rs1", "IL6"): 1e-9},
        ...                           cutoff=5e-8)
        >>> round(betas["rs1", "IL6"], 2)
        0.35
    """
    effect = {k: v for k, v in dict(
        cohens_d=cohens_d, cohens_ds=cohens_ds, fold_change=fold_change, fold_changes=fold_changes,
        odds_ratio=odds_ratio, odds_ratios=odds_ratios, rho=rho, pairs=pairs, beta=beta, betas=betas).items()
        if v is not None}
    require(len(effect) == 1, "give the effects as one of cohens_d, cohens_ds, fold_change, fold_changes, "
                              "odds_ratio, odds_ratios, rho, pairs, beta, betas")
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
