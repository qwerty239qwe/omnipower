"""Who is truly linked to whom, and how to draw people from that population."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from .layers import require


def products(a, b, i, j):
    """(a.T @ b)[i, j], without the whole product if it is large and few pairs are wanted."""
    if a.shape[1] * b.shape[1] <= max(1e6, 20 * len(i)):
        return (a.T @ b)[i, j]
    out, step = np.empty(len(i)), max(1, 4_000_000 // len(a))
    for s in range(0, len(i), step):
        some = slice(s, s + step)
        out[some] = np.einsum("kp,kp->p", a[:, i[some]], b[:, j[some]])
    return out


class Impossible(ValueError):
    """These links cannot all exist together."""


TOO_MUCH = ("these links are not jointly possible: some features would be more than fully explained by their "
            "partners; use a weaker rho or fewer shared partners")


def _weights(among, wanted):
    """Weights giving each target its wanted correlations, and how much of it they explain."""
    weights = wanted.copy()
    for k in np.flatnonzero((wanted != 0).sum(0) > 1):
        own = np.flatnonzero(wanted[:, k])
        weights[own, k] = np.linalg.solve(among[np.ix_(own, own)], wanted[own, k])
    return weights, (wanted * weights).sum(0)


def _drive(layer, drivers, targets, r, rel_drivers, rel_targets):
    """Let drivers explain targets: target = drivers @ weights + rest * (its own variation).

    Returns those parts, and which targets are impossible.
    """
    if not len(r):
        none = np.zeros(0, int)
        return (none, none, np.zeros((0, 0)), np.zeros(0)), np.zeros(len(rel_targets), bool)
    drivers, d = np.unique(drivers, return_inverse=True)
    targets, t = np.unique(targets, return_inverse=True)
    wanted = np.zeros((len(drivers), len(targets)))
    wanted[d, t] = r
    among = layer.correlation(drivers, drivers)
    weights, explained = _weights(among, wanted)
    # The links must also be possible before assay noise weakened everything.
    size = np.sqrt(rel_drivers[drivers])
    clean = among / np.outer(size, size)
    np.fill_diagonal(clean, 1)
    _, before = _weights(clean, wanted / size[:, None] / np.sqrt(rel_targets[targets]))
    bad = np.zeros(len(rel_targets), bool)
    bad[targets] = ~((np.maximum(explained, before) <= 1 + 1e-9)
                     & (np.minimum(explained, before) >= 0))
    return (drivers, targets, weights, np.sqrt(np.clip(1 - explained, 0, None))), bad


@dataclass(frozen=True, eq=False)
class Population:
    x: object           # layers
    y: object
    x_to_y: tuple       # drivers, targets, weights, rest
    y_to_x: tuple

    @classmethod
    def build(cls, x, y, i, j, r, rel_x, rel_y):
        """Links x[i] - y[j] with correlation r between the underlying normals.

        In each connected group of links one side drives the other, and the neighbours of a
        driver are linked too. The side that explains the other the least drives; on a tie,
        the pilot, then the smaller layer, then the one with the closest neighbours.
        """
        p, q = x.n_features, y.n_features

        def connect(x_drives):
            by_x = x_drives[group[i]]
            down, bad_y = _drive(x, i[by_x], j[by_x], r[by_x], rel_x, rel_y)
            up, bad_x = _drive(y, j[~by_x], i[~by_x], r[~by_x], rel_y, rel_x)
            return cls(x, y, down, up), np.concatenate([group[:p][bad_x], group[p:][bad_y]])

        if (x.factor is None and y.factor is None
                and len(set(i.tolist())) == len(set(j.tolist())) == len(i)):
            # Separate pairs without neighbours: either side may drive, and no other choice helps.
            group = np.zeros(p + q, int)
            population, bad = connect(np.array([True]))
            if len(bad):
                raise Impossible(TOO_MUCH)
            return population

        graph = coo_array((np.ones(len(i)), (i, p + j)), shape=(p + q, p + q))
        group = connected_components(graph, directed=False)[1]
        load = np.zeros((2, p + q))
        if len(i):
            np.maximum.at(load[0], group[p:], np.bincount(j, r**2, q))
            np.maximum.at(load[1], group[:p], np.bincount(i, r**2, p))
        # Without pilots there are no neighbours, so either side gives the same study.
        x_wins_ties = (x.factor is None and y.factor is None
                       or (x.factor is None, p) <= (y.factor is None, q))
        if x.factor is not None and y.factor is not None and p == q and len(i):
            # Then the one with the closest neighbours, so that the order of x and y is no matter.
            closeness = np.zeros((2, p + q))
            for k, (layer, ends, groups) in enumerate(((x, i, group[:p]), (y, j, group[p:]))):
                ends = np.unique(ends)
                np.add.at(closeness[k], groups[ends], (layer.correlation(ends)**2).sum(0))
            x_wins_ties = closeness[0] >= closeness[1]
        x_drives = load[0] <= load[1] + np.where(x_wins_ties, 1e-12, -1e-12)    # per group
        if x.drives:
            x_drives[:] = True

        population, bad = connect(x_drives)
        if len(bad) and not x.drives:       # the other side may still be able to drive these groups
            x_drives[np.unique(bad)] ^= True
            population, bad = connect(x_drives)
        if len(bad):
            raise Impossible(TOO_MUCH)
        return population

    def draw(self, n, rng):
        """Correlated standard normals for n people."""
        x0, y0 = self.x.normals(n, rng), self.y.normals(n, rng)
        x, y = x0.copy(), y0.copy()
        for source, out, own, (d, t, weights, rest) in ((x0, y, y0, self.x_to_y),
                                                        (y0, x, x0, self.y_to_x)):
            out[:, t] = source[:, d] @ weights + rest * own[:, t]
        return x, y

    def correlation(self, i, j):
        """True correlation of x normals i with y normals j, pair by pair; exactly 0 if unlinked."""
        r = np.zeros(len(i))
        kept_x, kept_y = np.ones(self.x.n_features), np.ones(self.y.n_features)
        kept_y[self.x_to_y[1]], kept_x[self.y_to_x[1]] = self.x_to_y[3], self.y_to_x[3]
        for source, a, b, kept, (d, t, weights, _) in ((self.x, i, j, kept_x, self.x_to_y),
                                                       (self.y, j, i, kept_y, self.y_to_x)):
            if not len(t):
                continue
            place = np.full(len(kept_y) if source is self.x else len(kept_x), -1)
            place[t] = np.arange(len(t))
            hit = np.flatnonzero(place[b] >= 0)
            rows, a = np.unique(a[hit], return_inverse=True)
            r[hit] += kept[rows[a]] * products(source.correlation(d, rows).T, weights, a, place[b[hit]])
        return r


def check_reliability(layer, reliability, name):
    """Noise caps how strongly two features of a pilot can correlate."""
    if layer.factor is None or (reliability == 1).all():
        return
    r = np.abs(layer.correlation(np.arange(layer.n_features)))
    np.fill_diagonal(r, 0)
    a, b = np.unravel_index(np.argmax(r - np.sqrt(np.outer(reliability, reliability))), r.shape)
    require(r[a, b] <= np.sqrt(reliability[a] * reliability[b]) + 1e-9,
            f"the {name} pilot has two features correlated at {r[a, b]:.2f}, which is impossible "
            f"with this reliability; raise the reliability for {name}")


def noise_fits(layer, reliability):
    """Could this pilot's correlations remain once this much assay noise is taken out?"""
    if layer.factor is None or (reliability == 1).all():
        return True
    f, shrink = layer.factor
    left = reliability - 1 + shrink         # the diagonal beyond (1 - shrink) * f.T @ f
    if left.min() >= 0:
        return True
    if len(left) > 2000:    # the full check would take minutes: reject only what is clearly impossible
        return left.max() >= 0
    signal = (1 - shrink) * (f.T @ f) + np.diag(left)
    return np.linalg.eigvalsh(signal)[0] >= -1e-9
