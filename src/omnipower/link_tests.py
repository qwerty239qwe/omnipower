"""P-values for Spearman correlations, true far out in the tail."""

import numpy as np
from scipy.special import gammaln, stdtr
from scipy.stats import t

from .layers import require


def _excess(square):
    """How much less surprising a rho is between ranks than between normals, per person.

    Finding rho among n unlinked people has a chance of about exp(-n * surprise). For normals the
    surprise is -log(1 - rho**2) / 2. For ranks it is that of the least unusual pair of rankings
    with this rho, solved numerically; this is the difference, within 4%. It starts as
    0.06 * rho**4 and ends at log(pi * e / 6) / 2 = 0.18.
    """
    return square**2 * (.06 + square * (-.0144 + square * (.3476 + square * (-.6413 + square * .3935))))


def _half_step(n):
    return 6 / (n * (n * n - 1))        # rho moves in steps, as people swap places


def _tail(rho, n):
    """Chance of a correlation of at least rho, from 0 to below 1, between ranks of n unlinked people."""
    t = stdtr(n - 2, -rho * np.sqrt((n - 2) / (1 - rho**2)))
    return t * np.exp(np.minimum(n * _excess(rho**2), 700))     # beyond 700, t is 0 already


def rank_p(rho, n, same_x=1, same_y=1):
    """spearman_p without checks. same_x, same_y: how many people share the lowest value (or highest)."""
    # Pulled in a little, since for rho = 1 the t formula says 0.
    rho = np.clip(np.abs(rho) - _half_step(n), 0, 1 - 1e-15)
    # No ordering of n people is rarer than 2 / n!.
    p = np.minimum(np.maximum(2 * _tail(rho, n), 2 * np.exp(-gammaln(n + 1.0))), 1)
    both = np.minimum(same_x, same_y)
    if np.any(both > 1):        # with zeros in one of the two only, p is on the safe side
        same_x, same_y = np.broadcast_to(same_x, p.shape), np.broadcast_to(same_y, p.shape)
        look = np.flatnonzero((both > 1) & (p < 0.1))
        for start in range(0, len(look), 50_000):       # to save memory
            part = look[start:start + 50_000]
            p[part] = np.maximum(p[part], _overlap_p(rho[part], n, n - same_x[part], n - same_y[part]))
    return p


def _overlaps(n, a, b):
    """For a people above zero in x and b in y: what each possible number k above zero in both means.

    Returns arrays, a row per a and b and a column per k: its chance, and that of its rarest order.
    Then, for the size of a sum of products: what rho = 1 adds to that expected of unlinked people,
    and for k alone the same for its usual sum, its largest and its smallest, and its variance.
    """
    k = np.arange(np.minimum(a, b).max() + 1)
    possible = (k >= a + b - n) & (k <= np.minimum(a, b))

    def log_choose(m, j):
        return gammaln(m + 1) - gammaln(j + 1) - gammaln(m - j + 1)

    with np.errstate(all="ignore"):
        chance = np.where(possible, np.exp(log_choose(a, k) + log_choose(n - a, b - k) - log_choose(n, b)), 0)
        rarest = np.where(possible, np.exp(-log_choose(a, k) - log_choose(b, k) - gammaln(k + 1)), 0)
        # Count ranks from that of the zeros, so that only the k people add to the sum.
        u, v = (n - a - 1) / 2, (n - b - 1) / 2     # these scores are u + 1, u + 2, ... u + a
        (sum_u, squares_u), (sum_v, squares_v) = (
            (m * w + m * (m + 1) / 2, m * w**2 + w * m * (m + 1) + m * (m + 1) * (2 * m + 1) / 6)
            for m, w in ((a, u), (b, v)))
        expected = sum_u * sum_v / n
        size = np.sqrt((squares_u - sum_u**2 / n) * (squares_v - sum_v**2 / n))
        usual = k * sum_u / a * sum_v / b
        two = np.where((a > 1) & (b > 1), (sum_u**2 - squares_u) * (sum_v**2 - squares_v)
                       / (a * (a - 1) * b * (b - 1)), 0)
        variance = k * squares_u / a * squares_v / b + k * (k - 1) * two - usual**2
    most = k * (u + a) * (v + b) - (u + a + v + b) * k * (k - 1) / 2 + (k - 1) * k * (2 * k - 1) / 6
    least = k * u * v + (u + v) * k * (k + 1) / 2 + k * (k + 1) * (k + 2) / 6
    return chance, rarest, np.broadcast_to(size, chance.shape), usual - expected, most - expected, least - expected, variance


def _overlap_p(rho, n, a, b):
    """Two-sided p-values when only a people are above zero in x and b in y.

    Then rho depends mostly on how many people are above zero in both. For each such number: the
    chance of it, times that of so strong a rho given it. The latter is that of ranks again, of as
    many people as give the same spread.
    """
    kinds, back = np.unique(np.stack([a, b]), axis=1, return_inverse=True)
    chance, rarest, size, usual, most, least, variance = (
        v[back.ravel()] for v in _overlaps(n, *kinds.astype(float)[:, :, None]))
    p = 0
    for sign, end in ((1, most), (-1, least)):
        need, reach = np.abs(rho)[:, None] * size - sign * usual, sign * (end - usual)
        varies = (variance > 1e-9) & (reach > 1e-9)
        share = need / np.where(varies, reach, 1)
        people = np.maximum(1 + reach**2 / np.where(varies, variance, 1), 2.5)
        tail = _tail(np.clip(np.abs(share), 0, 1 - 1e-12), people)
        tail = np.where(share <= 0, 1 - tail, np.where(share > 1 + 1e-6, 0, np.maximum(tail, rarest)))
        p = p + (chance * np.where(varies, tail, need <= 1e-6)).sum(1)
    return np.minimum(p, 1)


def weakest_rho(p, n):
    """The rho whose rank_p is p."""
    rho = 0.
    for _ in range(12):     # each round leaves less than a tenth of the error
        critical = t.isf(p / 2 * np.exp(-n * _excess(rho**2)), n - 2)
        rho = critical / np.sqrt(n - 2 + critical**2)
    return np.minimum(rho + _half_step(n), 1)


def spearman_p(rho, n):
    """Two-sided p-values for Spearman correlations between n people.

    rho: one correlation or an array of them, from any software.
    n: people with both measurements, at least 10: one number, or one per correlation.

    The usual p-values (scipy, pandas, R with exact=FALSE) come from a t-test. They are fine near
    0.05, but with 25 people a p of 1 in a million turns up 2.5 times as often as it says, so
    large panels report too many false links. Plans use these p-values; use them for the real
    data as well:

        rho = scipy.stats.spearmanr(x, y).statistic
        p = omnipower.spearman_p(rho, n=len(x))

    If many people share the same value in both, such as zero, these are too small. spearman_test
    allows for that.
    """
    rho, n = np.asarray(rho, float), np.asarray(n, float)
    require(not (np.abs(rho) > 1 + 1e-9).any(), "rho must be between -1 and 1")
    require((n >= 10).all(), "n must be at least 10; for fewer people try every order, "
                             "with scipy.stats.permutation_test")
    return rank_p(rho, n)[()]
