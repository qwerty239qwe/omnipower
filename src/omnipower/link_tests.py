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


def rank_p(rho, n):
    """spearman_p without checks."""
    # Pulled in a little, since for rho = 1 the t formula says 0.
    rho = np.clip(np.abs(rho) - _half_step(n), 0, 1 - 1e-15)
    p = 2 * stdtr(n - 2, -rho * np.sqrt((n - 2) / (1 - rho**2)))
    p = p * np.exp(np.minimum(n * _excess(rho**2), 700))    # beyond 700, p is 0 already
    # No ordering of n people is rarer than 2 / n!.
    return np.minimum(np.maximum(p, 2 * np.exp(-gammaln(n + 1.0))), 1)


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
    """
    rho, n = np.asarray(rho, float), np.asarray(n, float)
    require(not (np.abs(rho) > 1 + 1e-9).any(), "rho must be between -1 and 1")
    require((n >= 10).all(), "n must be at least 10; for fewer people try every order, "
                             "with scipy.stats.permutation_test")
    return rank_p(rho, n)[()]
