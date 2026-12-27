"""P-values for differences between two groups or two visits, one per feature."""

from functools import lru_cache

import numpy as np
from scipy.special import digamma, gammaln, polygamma, stdtr
from scipy.stats import binom


def t_test(a, b, moderate):
    """Two-sided equal-variance t-test per column; moderate=True shares variances, as limma.

    A feature that is constant everywhere gets p = 1 and has no say in the shared variance.
    """
    df = len(a) + len(b) - 2
    gap = a.mean(0) - b.mean(0)
    s2 = (_squares(a) + _squares(b)) / df
    flat = (np.ptp(a, axis=0) == 0) & (np.ptp(b, axis=0) == 0)
    return _t_p(gap, s2, df, 1 / len(a) + 1 / len(b), flat, a[0] != b[0], moderate)


def _squares(v):
    """Sum of squares around the mean, per column."""
    v = v - v.mean(0)
    v *= v
    return v.sum(0)


def paired_t_test(a, b, moderate):
    """The same for pairs: row k of a and row k of b belong together."""
    d = a - b
    return _t_p(d.mean(0), d.var(0, ddof=1), len(d) - 1, 1 / len(d), np.ptp(d, axis=0) == 0,
                d[0] != 0, moderate)


def _t_p(gap, s2, df, per_person, flat, apart, moderate):
    """flat: features without variation; apart: those among them that do differ."""
    s2[flat] = 0
    usable = ~flat
    if moderate and usable.sum() > 1:
        s2, df = _moderate(s2, df, usable)
        usable = ~flat | apart
    p = np.ones(len(gap))
    p[usable] = 2 * stdtr(df, -np.abs(gap[usable]) / np.sqrt(s2[usable] * per_person))
    return p


def variance_prior(v, df):
    """How true variances are spread over features (Smyth 2004), as limma's fitFDist.

    Returns (prior df, typical variance); the df is infinite if all could be equal.
    """
    logs = np.log(np.maximum(v, 1e-5 * np.median(v)))
    e = logs - digamma(df / 2) + np.log(df / 2)
    extra = e.var(ddof=1) - polygamma(1, df / 2)
    if extra <= 0:      # no more spread than chance gives
        return np.inf, v.mean()
    half = _trigamma_inverse(extra)
    return 2 * half, np.exp(e.mean() + digamma(half) - np.log(half))


def _moderate(s2, df, usable):
    """Pull each variance towards the typical one."""
    prior, typical = variance_prior(s2[usable], df)
    most = df * usable.sum()
    if np.isinf(prior):
        return np.full_like(s2, typical), most
    return (prior * typical + df * s2) / (prior + df), min(df + prior, most)


def _trigamma_inverse(x):
    if x > 1e7:
        return 1 / np.sqrt(x)
    if x < 1e-6:
        return 1 / x
    y = .5 + 1 / x      # Newton's method on 1 / trigamma, which is nearly straight
    for _ in range(50):
        tri = polygamma(1, y)
        step = tri * (1 - tri / x) / polygamma(2, y)
        y += step
        if -step / y < 1e-10:
            break
    return y


@lru_cache(maxsize=8)
def _log_factorials(largest):
    return gammaln(np.arange(largest + 1) + 1.0)


@lru_cache(maxsize=5_000)
def _fisher_table(total, n, m):
    """P-value for every possible split of `total` yeses: k among n cases, the rest among m."""
    k = np.arange(max(0, total - m), min(n, total) + 1)
    f = _log_factorials(n + m)
    pmf = np.exp(f[n] + f[m] + f[total] + f[n + m - total] - f[n + m]
                 - f[k] - f[n - k] - f[total - k] - f[m - total + k])
    rising = np.sort(pmf)
    upto = np.searchsorted(rising, pmf * (1 + 1e-7), side="right")   # ties, as R
    return k[0], np.minimum(1, np.cumsum(rising)[upto - 1])


def fisher(a, b):
    """Two-sided Fisher's exact test per column of zeros and ones."""
    yes_a, yes_b = a.sum(0).astype(int), b.sum(0).astype(int)
    p = np.empty(len(yes_a))
    for c, (x, y) in enumerate(zip(yes_a.tolist(), yes_b.tolist())):
        first, table = _fisher_table(x + y, len(a), len(b))
        p[c] = table[x - first]
    return p


def fisher_power(n, m, share_a, share_b, alpha):
    """Exact chance that Fisher's test gives p <= alpha."""
    a = binom.pmf(np.arange(n + 1), n, share_a)
    b = binom.pmf(np.arange(m + 1), m, share_b)
    power = 0.0
    for total in np.flatnonzero(np.convolve(a, b) > 1e-14).tolist():   # others cannot matter
        first, table = _fisher_table(total, n, m)
        k = first + np.flatnonzero(table <= alpha)
        power += a[k] @ b[total - k]
    return power
