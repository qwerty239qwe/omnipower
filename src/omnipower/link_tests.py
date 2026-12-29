"""P-values for Spearman correlations, true far out in the tail."""

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gammaln, ndtr, stdtr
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


def _rarest(n):
    return 2 * np.exp(-gammaln(n + 1.0))        # no ordering of n people is rarer


def rank_p(rho, n):
    """spearman_p without checks."""
    # Pulled in a little, since for rho = 1 the t formula says 0.
    rho = np.clip(np.abs(rho) - _half_step(n), 0, 1 - 1e-15)
    return np.minimum(np.maximum(2 * _tail(rho, n), _rarest(n)), 1)


def ranks_p(rho, x, y, i, j):
    """The same for features i of x with j of y, tables of centred ranks, allowing for repeated values."""
    n = len(x)
    p = rank_p(rho, n)
    look = np.flatnonzero(p < 0.1)      # the result is never smaller, so the others don't matter
    if not len(look):
        return p
    (x_ties, x_at), (y_ties, y_at) = ((_Ties(v[:, own]), at) for v, k in ((x, i), (y, j))
                                      for own, at in [np.unique(k[look], return_inverse=True)])
    if n <= 200:        # beyond that, p is as good without this
        for one, own, other, theirs in ((x_ties, x_at, y_ties, y_at), (y_ties, y_at, x_ties, x_at)):
            split = np.flatnonzero((one.values[own] == 2) & (other.values[theirs] > 2))
            for people in np.unique(one.common[own[split]]):
                some = look[split[one.common[own[split]] == people]]
                size, chance = _split_p(n, int(people))
                p[some] = np.maximum(p[some], chance[np.searchsorted(size, np.abs(rho[some]) - 1e-9)])
    both = np.flatnonzero((x_ties.common[x_at] > 1) & (y_ties.common[y_at] > 1))
    step = max(1, 2_000_000 // n)       # to save memory
    for part in (both[s:s + step] for s in range(0, len(both), step)):
        p[look[part]] = np.maximum(p[look[part]], _tied_p(rho[look[part]], n, x_ties, y_ties, x_at[part], y_at[part]))
    middle = ~x_ties.one_sided[x_at] & ~y_ties.one_sided[y_at] & (p[look] < 0.01)
    for k in np.flatnonzero(middle & (x_ties.common[x_at] > n / 2) & (y_ties.common[y_at] > n / 2)):
        p[look[k]] = max(p[look[k]], _sides_p(abs(rho[look[k]]), n, x_ties, y_ties, x_at[k], y_at[k]))
    return p


def _sides_p(rho, n, x, y, i, j):
    """P-value where most people share the middle value of both, as with losses and gains of a gene.

    Then rho depends mostly on how many people are on the same side in both, or on opposite ones: this
    goes through all such tables. Exact if there is only one value on each side.
    """
    (below, above), (left, right) = x.sides[0][:, i], y.sides[0][:, j]
    same = [(above, right), (below, left)]
    cells = np.ogrid[tuple(slice(0, min(pair) + 1) for pair in same + [(above, left), (below, right)])]
    if np.prod([c.size for c in cells]) > 200_000:
        return 0.0      # so many people are off the middle that _tied_p will do
    up, down, up_left, down_right = cells
    rest = [above - up - up_left, below - down - down_right, right - up - down_right, left - down - up_left]
    rest.append(n - below - above - left - right + up + down + up_left + down_right)
    possible = np.logical_and.reduce(np.broadcast_arrays(*(v >= 0 for v in rest)))
    ways = sum(gammaln(np.maximum(v, 0) + 1.0) for v in [*cells, *rest])
    margins = [below, above, n - below - above, left, right, n - left - right]
    chance = np.where(possible, np.exp(gammaln(np.array(margins) + 1.0).sum() - gammaln(n + 1.0) - ways), 0)
    (x_low, x_high), (y_low, y_high) = x.sides[1][:, i], y.sides[1][:, j]
    (x_low2, x_high2), (y_low2, y_high2) = x.sides[2][:, i], y.sides[2][:, j]
    total = up * x_high * y_high + down * x_low * y_low + up_left * x_high * y_low + down_right * x_low * y_high
    # Between people on the same sides; what is left of rounding counts as none.
    spread = sum(c * (a2 * b2 - (a * b)**2) for c, a, a2, b, b2 in (
        (up, x_high, x_high2, y_high, y_high2), (down, x_low, x_low2, y_low, y_low2),
        (up_left, x_high, x_high2, y_low, y_low2), (down_right, x_low, x_low2, y_high, y_high2)))
    spread, apart = np.where(spread > 1e-14, np.sqrt(np.maximum(spread, 0)), 1e-12), total - x.sum[i] * y.sum[j] / n
    return float((chance * (ndtr((apart - rho + 1e-9) / spread) + ndtr((-apart - rho + 1e-9) / spread))).sum())


def _log_choose(m, j):
    return gammaln(m + 1) - gammaln(j + 1) - gammaln(m - j + 1)


@lru_cache(1000)
def _split_p(n, people):
    """Every |rho| of a feature with two values, one of them shared by so many people, with one that
    has no repeats, and how often chance gives one as strong. This is the Mann-Whitney test."""
    others = n - people
    ways = np.zeros((people + 1, people * others + 1))      # members so far, times one is above an other
    ways[0, 0] = 1
    for rank in range(1, n + 1):
        for k in range(min(people, rank), max(0, rank - others - 1), -1):
            ways[k, rank - k:] += ways[k - 1, :ways.shape[1] - (rank - k)]
    apart = np.abs(2 * np.arange(ways.shape[1]) - people * others)
    size, back = np.unique(apart, return_inverse=True)
    chance = np.bincount(back, ways[-1])[::-1].cumsum()[::-1] / ways[-1].sum()
    return size * np.sqrt(3 / (people * others * (n * n - 1))), np.append(chance, 0)


class _Ties:
    """Features with repeated values, from a table of centred ranks: one column each, sorted.

    Ranks are counted from the most common value, often zero, so that only people with another one
    add to a sum of products. A feature with nothing above it is turned round.
    """

    def __init__(self, x):
        n, features = x.shape
        ranks, rows = np.sort(x, 0), np.arange(n)[:, None]
        starts = np.ones((n + 1, features), bool)
        starts[1:n] = ranks[1:] != ranks[:-1]
        first = np.maximum.accumulate(np.where(starts[:n], rows, 0))
        last = np.minimum.accumulate(np.where(starts[1:], rows, n)[::-1])[::-1]
        self.values = starts[:n].sum(0)
        share = last - first + 1        # people with the same value, and a place among them
        up, down = rows - first + 1, last - rows + 1
        ranks -= ranks[share.argmax(0), np.arange(features)]
        self.turned = t = ranks[-1] <= 0
        ranks[:, t], share[:, t] = -ranks[::-1][:, t], share[::-1][:, t]
        up[:, t], down[:, t] = down[::-1][:, t], up[::-1][:, t]
        self.common, self.one_sided = share.max(0), ranks[0] >= 0
        off = np.stack([ranks < 0, ranks > 0])
        people = off.sum(1)         # below the common value, above it; and their mean rank, and mean square
        self.sides = people, *((off * v).sum(1) / np.maximum(people, 1) for v in (ranks, ranks**2))
        self.sum, self.squares = ranks.sum(0), (ranks**2).sum(0)
        self.ranks, self.up, self.down = ranks, up, down[::-1]
        # Outwards in: rank, place, and log of the ways to choose who of the last value is included.
        self.top = np.maximum(ranks, 0)[::-1], self.down, _log_choose(share, down)[::-1]
        self.bottom = np.maximum(-ranks, 0), up, _log_choose(share, up)


def _largest_sums(sides, m):
    """The largest sum of 1 to m products of ranks, and log of the number of ways to get it."""
    gains, ways = [], []
    for x, i, y, j in sides:
        (u, u_place, u_ways), (v, v_place, v_ways) = ([a[:m, k] for a in side] for side, k in ((x, i), (y, j)))
        gain = u * v
        # Swapping people changes nothing if they share a value of x or of y.
        way = np.diff(np.log(np.maximum(u_place, v_place)).cumsum(0) + u_ways + v_ways, axis=0, prepend=0)
        gains.append(gain)
        ways.append(np.where(gain > 0, way, -1e4))      # there are no more such people
    gain, way = np.concatenate(gains), np.concatenate(ways)
    if len(sides) > 1:
        order = np.argsort(-gain, 0, kind="stable")[:m]
        gain, way = np.take_along_axis(gain, order, 0), np.take_along_axis(way, order, 0)
    return gain.cumsum(0), way.cumsum(0)


def _tied_p(rho, n, x, y, i, j):
    """Two-sided p-values for features i of x and j of y, both _Ties.

    rho depends mostly on how many people have an uncommon value in both. For each such number k: the
    chance of it, times that of so strong a rho given it. The latter is that of ranks again, of as
    many people as give the same spread, but no less than that of the most extreme arrangement.
    """
    a, b = n - x.common[i], n - y.common[j]     # people with an uncommon value
    k = np.arange(1, np.minimum(a, b).max() + 1)[:, None]
    m = len(k)
    one_sided = x.one_sided[i] & y.one_sided[j]
    sides = [(x.top, i, y.top, j)] + ([] if one_sided.all() else [(x.bottom, i, y.bottom, j)])
    most, most_ways = _largest_sums(sides, m)
    # The smallest sum: of the k lowest, paired the other way round.
    low_x, low_y = (np.take_along_axis(v.ranks[:, c], np.minimum(v.common[c] + k - 1, n - 1), 0)
                    for v, c in ((x, i), (y, j)))
    sum_x, sum_y = low_x.cumsum(0), low_y.cumsum(0)
    least = sum_x * sum_y / k - np.sqrt(np.maximum((low_x**2).cumsum(0) - sum_x**2 / k, 0)
                                        * np.maximum((low_y**2).cumsum(0) - sum_y**2 / k, 0))
    least_ways = np.zeros(least.shape)
    if len(sides) > 1:
        other, other_ways = _largest_sums([(x.top, i, y.bottom, j), (x.bottom, i, y.top, j)], m)
        least, least_ways = np.where(one_sided, least, -other), np.where(one_sided, least_ways, other_ways)

    expected, usual = x.sum[i] * y.sum[j] / n, k * x.sum[i] / a * y.sum[j] / b
    two = np.where((a > 1) & (b > 1), (x.sum[i]**2 - x.squares[i]) * (y.sum[j]**2 - y.squares[j])
                   / np.maximum(a * (a - 1.) * b * (b - 1.), 1), 0)
    variance = k * x.squares[i] / a * y.squares[j] / b + k * (k - 1) * two - usual**2
    with np.errstate(invalid="ignore"):         # impossible numbers of people
        chance = np.where((k >= a + b - n) & (k <= np.minimum(a, b)),
                          np.exp(_log_choose(a, k) + _log_choose(n - a, b - k) - _log_choose(n, b)), 0)
        one_way = -_log_choose(a, k) - _log_choose(b, k) - gammaln(k + 1)
        nobody = np.where(a + b <= n, np.exp(_log_choose(n - a, b) - _log_choose(n, b)), 0)
    rho, size = rho * np.where(x.turned[i] == y.turned[j], 1, -1), np.abs(rho)
    p = nobody * (np.abs(expected) >= size - 1e-9)
    for sign, end, ways in ((1, most, most_ways), (-1, least, least_ways)):
        need, reach = size + sign * (expected - usual), sign * (end - usual)
        varies = (variance > 1e-12) & (reach > 1e-9)
        share = need / np.where(varies, reach, 1)
        people = np.maximum(1 + reach**2 / np.where(varies, variance, 1), 2.5)
        tail = np.maximum(_tail(np.clip(np.abs(share), 0, 1 - 1e-12), people),
                          np.exp(np.minimum(np.nan_to_num(one_way, nan=-1e4) + ways, 0)))
        tail = np.where(share <= 0, 1 - tail, np.where(share > 1 + 1e-6, 0, tail))
        p = p + (chance * np.where(varies, tail, need <= 1e-9)).sum(0)
        # Overall too, nothing is rarer than the most extreme arrangement.
        side = np.flatnonzero(sign * rho > 0)
        places = np.maximum(x.up[:, i[side]], (y.up if sign > 0 else y.down)[:, j[side]])
        p[side] = np.maximum(p[side], np.exp(np.log(places).sum(0) - gammaln(n + 1)))
    return np.minimum(p, 1)


def weakest_rho(p, n):
    """The rho whose rank_p is p; 1 if there is none."""
    rho = 0.
    for _ in range(12):     # each round leaves less than a tenth of the error
        critical = t.isf(p / 2 * np.exp(-n * _excess(rho**2)), n - 2)
        rho = critical / np.sqrt(n - 2 + critical**2)
    return np.where(p < _rarest(n), 1, np.minimum(rho + _half_step(n), 1))


def spearman_p(rho: float | ArrayLike, n: int | ArrayLike) -> float | np.ndarray:
    """Calculate p-values for given Spearman correlations.

    Standard p-values (scipy, pandas, R with exact=FALSE) are based on a t-test. They are accurate near 0.05,
    but with 25 participants a p-value of 1 in a million occurs 2.5 times as often as it should, so large panels
    yield too many false links. Plans use the p-values of this function.

    If many participants share the same value in both features, such as zero, these p-values are too small as
    well. `spearman_test` accounts for this, but requires the data.

    Args:
        rho: Spearman correlations between -1 and 1, from any software: one value, or an array.
        n: Number of participants with both measurements, at least 10: one value, or one per correlation.

    Returns:
        Two-sided p-values, one per correlation.

    Raises:
        ValueError: If a correlation is not between -1 and 1, or there are fewer than 10 participants.

    Examples:
        >>> import omnipower as op
        >>> float(round(op.spearman_p(0.8, n=25), 7))
        4.1e-06
    """
    rho, n = np.asarray(rho, float), np.asarray(n, float)
    require(not (np.abs(rho) > 1 + 1e-9).any(), "rho must be between -1 and 1")
    require((n >= 10).all(), "n must be at least 10; for fewer participants use an exact permutation test, "
                             "scipy.stats.permutation_test")
    return rank_p(rho, n)[()]
