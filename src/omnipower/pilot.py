"""What a pilot table says about one layer."""

import numpy as np
from scipy import stats
from scipy.sparse import csr_array, issparse

from .layers import require


def _name_columns(bad, ids):
    names = [str(ids[k]) if ids else f"number {k + 1}" for k in np.flatnonzero(bad)]
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")


def check_columns(bad, ids, message):
    require(not bad.any(), f"{message}: column(s) {_name_columns(bad, ids)}")


def check_order(table, labels, name):
    """Two pandas objects must list the same samples in the same order."""
    if hasattr(table, "columns") and hasattr(labels, "index") and not callable(labels.index):
        require(list(table.index) == list(labels.index),
                f"{name} must list the samples in the same order as the pilot, with the same "
                f"index; try {name}.loc[table.index]")


def _any_missing(labels):
    return any(g is None or str(g) in ("", "nan", "NaN", "<NA>", "NaT") for g in labels)


def read_table(table, groups, missing=False):
    """Values (samples x features), column IDs or None, and each sample's group number."""
    ids = tuple(map(str, table.columns)) if hasattr(table, "columns") else None
    try:
        values = np.asarray(table, float)
    except (TypeError, ValueError):
        raise ValueError("the pilot must contain only numbers, with samples in rows and features in columns; "
                         "remove sample IDs and metadata") from None
    require(values.ndim == 2 and values.shape[1], "the pilot must be a table: samples x features")
    require(len(values) >= 4, f"the pilot requires at least 4 samples, got {len(values)}")
    check_columns(~(np.isfinite(values) | (missing & np.isnan(values))).all(0), ids,
                  "the pilot has missing or infinite values; impute them or drop the features")
    if groups is None:
        return values, ids, np.zeros(len(values), int)
    check_order(table, groups, "groups")
    groups = np.asarray(groups, object)
    require(not _any_missing(groups.ravel()), "groups has missing labels")
    require(groups.shape == (len(values),),
            f"groups must have one label per sample ({len(values)})")
    names, index, sizes = np.unique(groups.astype(str), return_inverse=True, return_counts=True)
    require((sizes > 1).all(), f"group '{names[np.argmin(sizes)]}' has only one sample")
    require(len(values) - len(names) >= 3, "too few samples for this many groups")
    return values, ids, index


class Named:
    """A bare table with column names."""

    def __init__(self, values, columns):
        self.values = values
        if columns is not None:
            self.columns = columns

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.values, dtype)

    def __len__(self):
        return len(self.values)


def read_cells(table, donor, groups, depth, features):
    """Counts (cells x genes, sparse), each cell's sample number, and per sample its group and
    person (None if no donor is in two groups); then depth per cell and gene names."""
    ids = tuple(map(str, table.columns)) if hasattr(table, "columns") else features
    for labels, name in ((donor, "donor"), (groups, "groups"), (depth, "depth")):
        check_order(table, labels, name)
    try:
        y = csr_array(table if issparse(table) else np.asarray(table, float), dtype=float)
    except (TypeError, ValueError):
        raise ValueError("the pilot must contain only numbers, with cells in rows and genes in columns") from None
    require(ids is None or len(ids) == y.shape[1],
            f"features must have one name per column ({y.shape[1]})")
    require(np.isfinite(y.data).all() and (y.data >= 0).all() and (y.data == np.round(y.data)).all(),
            "SingleCell requires raw counts (whole numbers), not normalised values")
    labels = []
    for v, name in ((donor, "donor"), (["all"] * y.shape[0] if groups is None else groups, "groups")):
        v = np.asarray(v, object)
        require(v.shape == (y.shape[0],), f"{name} must have one label per cell ({y.shape[0]})")
        require(not _any_missing(v), f"{name} has missing labels")
        labels.append(v.astype(str))
    require(depth is not None or y.shape[1] >= 10,
            "with fewer than 10 genes, specify depth, the total reads per cell")
    depth = np.asarray(y.sum(1) if depth is None else depth, float).ravel()
    require(depth.shape == (y.shape[0],) and np.isfinite(depth).all() and (depth > 0).all(),
            "every cell requires a depth above zero; drop empty cells")
    names, first, sample = np.unique(np.array(labels), axis=1, return_index=True,
                                     return_inverse=True)
    sample = sample.ravel()
    few = np.bincount(sample) < 2
    require(not few.any(), "every donor requires at least 2 cells (in each group); fewer for "
                           + ", ".join(names[0, few][:5]))
    who = names[0]
    group = np.asarray(["all"] * y.shape[0] if groups is None else groups, object)[first]
    seen = np.unique(who, return_counts=True)[1]
    if (seen == 1).all():
        return y, sample, None if groups is None else group, None, depth, ids
    kinds = len(np.unique(names[1]))
    odd = np.unique(who)[seen != kinds]
    require(kinds == 2, "donors in several groups require exactly two groups: before and after")
    require(not len(odd), "either all donors or none must have cells in both groups; only one group for "
                          + ", ".join(odd[:5]))
    return y, sample, group, who, depth, ids


def sum_cells(y, sample, depth):
    """Counts and depth per sample, the cells' dispersion per gene, how much of it is left in a
    sample, how much uneven depth of its cells adds to that, and each sample's number of cells."""
    k = sample.max() + 1
    n = np.bincount(sample)[:, None]
    s = depth / depth.mean()
    add = csr_array((np.ones(len(sample)), (sample, np.arange(len(sample)))))
    sums, size, squares = (add @ y).toarray(), add @ s, add @ s**2
    mean = sums / size[:, None]
    # Sum over cells of (count - s * mean)**2, without filling in the zeros.
    off = ((add @ (y * y)).toarray() - 2 * mean * (add @ (y * s[:, None])).toarray()
           + mean**2 * squares[:, None])
    excess = (off * n / (n - 1) - sums).sum(0)
    phi = np.maximum(0, excess / np.maximum((mean**2 * squares[:, None]).sum(0), 1e-300))
    left = squares / size**2
    return sums, add @ depth, phi, left.mean(), (left * n[:, 0]).mean(), n[:, 0]


def fill_low(logs, index, ids):
    """Logs with values below the detection limit replaced by what is expected there, and the SD
    within groups of all values, seen or not. By EM, for a normal cut off at the lowest value."""
    lost = np.isnan(logs)
    check_columns((2 * group_sums(lost.astype(float), index) > group_sizes(index)).any(0), ids,
                  "more than half of the values are missing (in a group); drop the features")
    limit = np.nanmin(logs, axis=0)
    x, unsure = np.where(lost, limit, logs), 0.0
    for _ in range(200):
        mean = group_sums(x, index) / group_sizes(index)
        sd = np.sqrt((((x - mean)**2 + lost * unsure).sum(0)) / (len(x) - index.max() - 1))
        sd = np.maximum(sd, 1e-12)
        z = (limit - mean) / sd
        below = np.exp(stats.norm.logpdf(z) - stats.norm.logcdf(z))
        x = np.where(lost, mean - sd * below, logs)
        unsure = sd**2 * (1 - z * below - below**2)
    return x, sd


def control_rows(groups, control, n):
    """Which samples are the controls; all of them if no control label is given."""
    if control is None:
        return np.ones(n, bool)
    require(groups is not None, "control requires groups: it names one of them")
    # Labels 0 and 1 may have become 0.0 and 1.0 in pandas, hence both comparisons.
    labels = list(np.asarray(groups, object))
    rows = np.array([bool(g == control) or str(g) == str(control) for g in labels])
    require(rows.any(), f"no sample is in the control group {control!r}; the groups are "
                        + ", ".join(sorted({repr(str(g)) for g in labels})[:10]))
    return rows


def pair_rows(table, groups, person):
    """Row numbers of each person's two visits, or None without person."""
    if person is None:
        return None
    require(groups is not None, "person requires groups: the visit of each sample")
    check_order(table, person, "person")
    require(not _any_missing(np.asarray(person, object).ravel()), "person has missing labels")
    who, visit = (np.asarray(v, object).astype(str) for v in (person, groups))
    require(who.shape == visit.shape == (len(table),),
            f"person must have one label per sample ({len(table)})")
    visits = np.unique(visit)
    require(len(visits) == 2, f"with person, groups must have two labels, got {len(visits)}")
    people = np.unique(who)
    rows = [{p: k for k, p in enumerate(who) if visit[k] == v} for v in visits]
    odd = [p for p in people if (who == p).sum() != 2 or any(p not in r for r in rows)]
    require(not odd, "each person must have one sample in each group; not the case for "
                     + ", ".join(odd[:5]))
    require(len(people) >= 4, f"the pilot requires at least 4 participants, got {len(people)}")
    return tuple(np.array([r[p] for p in people]) for r in rows)


def group_sums(values, index):
    """Sum over each sample's own group, one row per sample."""
    sums = np.zeros((index.max() + 1, *values.shape[1:]))
    np.add.at(sums, index, values)
    return sums[index]


def group_sizes(index):
    return np.bincount(index)[index][:, None]


def check_variation(residuals, scale, ids):
    check_columns(np.abs(residuals).max(0) <= 1e-12 * scale, ids,
                  "no variation between samples (within groups, if given); drop the features")


def remove_groups(values, index):
    """Each value minus the mean of its group."""
    return values - group_sums(values, index) / group_sizes(index)


def pooled_sd(residuals, index):
    return np.sqrt((residuals**2).sum(0) / (len(residuals) - index.max() - 1))


def level_error(residuals, index):
    """Standard error of the typical log variance: how much it moves when each sample is left out.

    One unusual person moves many features at once, so more features do not make this smaller.
    """
    m, squares, size = len(residuals), residuals**2, group_sizes(index)
    total = squares.sum(0)
    left = np.maximum(total - squares * size / (size - 1), 0.01 * total)    # some have one such person only
    level = np.log(left).mean(1)
    return float(np.sqrt((m - 1) / m * ((level - level.mean())**2).sum()))


def correlation_factor(residuals):
    """(F, shrink): correlations are (1 - shrink) * F.T @ F off the diagonal.

    Uses normal scores. Small pilots give wild correlations, so they are pulled towards
    zero by the Schafer-Strimmer amount. None if there is a single feature.
    """
    m, p = residuals.shape
    if p == 1:
        return None
    f = stats.norm.ppf((stats.rankdata(residuals, axis=0) - 0.5) / m)
    f -= f.mean(0)
    f /= np.sqrt((f**2).sum(0))
    total = max(((f @ f.T)**2).sum() - p, 1e-12)            # sum of r**2 over i != j
    z = f * np.sqrt(m - 1)
    products = ((z**2).sum(1)**2 - (z**4).sum(1)).sum()     # sum of (z_i z_j)**2
    noise = m / (m - 1)**3 * (products - m * total * ((m - 1) / m)**2)
    return f, float(np.clip(noise / total, 0, 1))
