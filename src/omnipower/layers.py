"""What one kind of measurement looks like."""

from copy import copy
from numbers import Integral

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr, ndtri, stdtrit
from scipy.stats import gamma, poisson

from .group_tests import variance_prior


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _counting_noise(counts):
    """Variance that counting alone adds to log(count + 0.5), roughly."""
    means = np.geomspace(0.05, 1000, 60)
    k = np.arange(1500)
    weight, logs = poisson.pmf(k, means[:, None]), np.log(k + 0.5)
    noise = weight @ logs**2 - (weight @ logs)**2
    return np.where(counts > 1000, 1 / np.maximum(counts, 1), np.interp(counts, means, noise))


def _redraw(f, df, rng):
    """Another table like f, people x features, that could be behind the same pilot.

    Covariances f.T @ f follow an inverse Wishart law, so that for any weighted sum of features
    the variance is that of f times df / chi-squared(df).
    """
    m = len(f)
    half = np.tril(rng.standard_normal((m, m)), -1)
    half[np.diag_indices(m)] = np.sqrt(rng.chisquare(df + m - 1 - np.arange(m)))
    return np.sqrt(df) * solve_triangular(half, f, lower=True)


class _Layer:
    """Features sharing a distribution. Parameters are scalars or one per feature.

    features: how many, or a list of unique IDs.
    """

    counts = False
    drives = False      # Genotype: always the cause of its links
    linear = False      # Genotype, PolygenicScore: tested by regression, not by ranks
    factor = None   # from a pilot: (F, shrink), see pilot.correlation_factor
    pilot = None    # from a pilot: (variances, their df, prior df, typical variance)
    residuals = None    # from a pilot: its people, on the scale of the test, each feature with length 1
    doubt = 0.0     # from a pilot: see pilot.level_error
    between = within = None     # from a pilot of people measured twice, see learn_pairs
    noise = 0.0     # part of the pilot's variances that sample() adds by itself
    extra = 0.0     # SingleCell pilots: variance from the cells that a new study samples
    steady = 1.0    # share of the variation that belongs to the person, not to the sample taken
    note = None     # for every result
    compositional = False
    learned = False         # Binary and Genotype: from a pilot
    baseline_known = True   # False: a pilot mixing cases and controls, unlabelled
    effect_name, no_effect = "fold_change", 1.0     # what a group difference is called

    def __init__(self, features, **params):
        params = {k: np.asarray(v, float) for k, v in params.items()}
        for name, v in params.items():
            require(v.ndim <= 1 and v.size and np.isfinite(v).all(),
                    f"{name} must be a finite number, or one per feature")
        self.ids = None
        if features is None:
            features = max(v.size for v in params.values())
        elif not isinstance(features, Integral):
            require(np.ndim(features) == 1, "features must be a whole number or a list of IDs")
            self.ids = tuple(str(i) for i in features)
            require(len(set(self.ids)) == len(self.ids), "feature IDs must be unique")
            features = len(self.ids)
        self.n_features = int(features)
        require(self.n_features >= 1, "a layer needs at least one feature")
        for name, v in params.items():
            require(v.size in (1, self.n_features),
                    f"{name} has {v.size} values for {self.n_features} features")
            setattr(self, name, np.broadcast_to(v, (self.n_features,)))

    def describe(self):
        """The numbers behind this layer, for a record of a plan. No person's values."""
        names = ("mean", "sd", "cv", "missing", "dispersion", "log_sd", "log_var", "absent", "p", "maf",
                 "cells", "cell_dispersion", "compositional", "between", "within")
        return {"layer": type(self).__name__, "features": self.n_features, "ids": self.ids,
                "from_pilot": self.pilot is not None or self.learned} | {k: getattr(self, k) for k in names if getattr(self, k, None) is not None}

    def normals(self, n, rng):
        """Standard normals (samples x features), correlated as in the pilot."""
        if self.factor is None:
            return rng.standard_normal((n, self.n_features))
        f, shrink = self.factor
        # In place, here and below: on large panels new tables take longer than the sums.
        z, own = rng.standard_normal((n, len(f))) @ f, rng.standard_normal((n, self.n_features))
        z *= np.sqrt(1 - shrink)
        own *= np.sqrt(shrink)
        z += own
        return z

    def learn_variance(self, variance, df, residuals, index):
        """Remember how well the pilot knows each feature's variance, and that of all of them."""
        from . import pilot
        prior = variance_prior(variance, df) if len(variance) > 1 else (0.0, 0.0)
        self.pilot = variance, df, *prior
        self.residuals = residuals / np.sqrt((residuals**2).sum(0))
        self.doubt = pilot.level_error(residuals, index)

    def learn_pairs(self, values, pairs, ids, scale):
        """Learn from people measured twice, on the scale of the test.

        What counts is how much a person changes between visits. That is what the pilot's
        variances mean from here on; the variation between people is kept apart.
        """
        from . import pilot
        first, second = (values[rows] for rows in pairs)
        change = first - second
        change = change - change.mean(0)
        pilot.check_variation(change, scale, ids)
        visit = change.var(0, ddof=1) / 2
        self.between = np.maximum(0, ((first + second) / 2).var(0, ddof=1) - visit / 2)
        self.factor = pilot.correlation_factor(change)
        self.learn_variance(visit, len(change) - 1, change, np.zeros(len(change), int))
        self._set_parts(visit)

    def _set_parts(self, visit):
        if self.counts:     # some real change must remain once counting noise is taken out
            visit = np.maximum(visit - self.noise, 0.0025) + self.noise
        self.set_variance(self.between + visit)
        self.within = self.between / (self.between + visit - self.noise + self.extra)

    def redrawn(self, rng):
        """This layer with variances that could be the true ones, given the pilot.

        Taken at face value, a small pilot flatters: features whose variance it
        underestimates by luck look easy to find.
        """
        if self.pilot is None:
            return self
        variance, df, prior, typical = self.pilot
        if np.isinf(prior):
            variance = np.full(self.n_features, typical)
        else:
            variance = ((prior * typical + df * variance)
                        / rng.chisquare(prior + df, self.n_features))
        return self._varying(variance)

    def redrawn_together(self, rng):
        """The same for sums over many features: those that vary together are misjudged together,
        so this redraws all variances and correlations at once. rng None: as the pilot has them.

        Unlike factor, this keeps how extreme each person is, and does not pull correlations to
        zero. Both are right for a single pair, but would make every sum vary too little.
        """
        variance, df, prior, typical = self.pilot
        f = self.residuals if rng is None else _redraw(self.residuals, df, rng)
        size = (f**2).sum(0)
        moderated = typical if np.isinf(prior) else (prior * typical + df * variance) / (prior + df)
        layer = self._varying(moderated * size)
        layer.factor = f / np.sqrt(size), 0.0
        return layer

    def _varying(self, variance):
        layer = copy(self)
        layer.set_variance(variance) if self.between is None else layer._set_parts(variance)
        return layer

    def limit(self, sign):
        return np.exp(sign * stdtrit(self.pilot[1], 0.975) * self.doubt)

    def at_limit(self, sign):
        """This layer if everything varies more (sign = 1) or less (-1) than in the pilot, by as
        much as the pilot leaves open: its people may all be more alike than most, or less."""
        variance, df, prior, typical = self.pilot
        factor = self.limit(sign)
        layer = self._varying(variance * factor)
        layer.pilot = variance * factor, df, prior, typical * factor
        return layer

    def draw_pairs(self, n, rng, count_rng, effect, within, **same_people):
        """The same people twice, changed by effect the first time. within: correlation
        between a person's two underlying values. same_people: for sample()."""
        same = self.normals(n, rng)
        first, second = (np.sqrt(within) * same + np.sqrt(1 - within) * self.normals(n, rng)
                         for _ in range(2))
        return (self.sample(first, count_rng, effect, **same_people),
                self.sample(second, count_rng, **same_people))

    def fill(self, *tables):
        """The tables of one study with missing values filled in, as the built-in tests need."""
        return tables

    def draw(self, n, rng, count_rng, effect):
        """People (samples x features) whose features are changed by effect."""
        return self.sample(self.normals(n, rng), count_rng, effect)

    def correlation(self, i, of=None):
        """Correlation of features `of` (default: every feature) with features i."""
        of = np.arange(self.n_features) if of is None else of
        same = of[:, None] == i
        if self.factor is None:
            return same.astype(float)
        f, shrink = self.factor
        return np.where(same, 1, (1 - shrink) * (f[:, of].T @ f[:, i]))


class Normal(_Layer):
    """Continuous, roughly symmetric values: scores, transformed measurements."""

    effect_name, no_effect = "cohens_d", 0.0
    spread = property(lambda self: self.sd)

    def __init__(self, mean=0.0, sd=1.0, features=None):
        super().__init__(features, mean=mean, sd=sd)
        require((self.sd > 0).all(), "sd must be positive")

    @classmethod
    def from_pilot(cls, table, groups=None, person=None):
        """Learn mean, SD and correlations from a table of samples x features.

        groups: one label per sample; differences between groups are removed first.
        person: who each sample is from, if everyone was measured twice, once in each group.
        """
        from . import pilot
        values, ids, index = pilot.read_table(table, groups)
        pairs = pilot.pair_rows(table, groups, person)
        residuals = pilot.remove_groups(values, index)
        sd = pilot.pooled_sd(residuals, index)
        pilot.check_variation(residuals, np.abs(values).max(0), ids)
        layer = cls(values.mean(0), sd, ids or values.shape[1])
        layer.factor = pilot.correlation_factor(residuals)
        layer.learn_variance(sd**2, len(values) - index.max() - 1, residuals, index)
        if pairs:
            layer.learn_pairs(values, pairs, ids, np.abs(values).max(0))
        return layer

    def set_variance(self, variance):
        self.sd = np.sqrt(variance)

    def sample(self, z, rng=None, effect=0.0):
        """Turn standard normals (samples x features) into measurements."""
        return self.mean + self.sd * (z + effect)

    def for_test(self, values):
        return values


class LogNormal(_Layer):
    """Positive, skewed values: metabolites, proteins, cytokines.

    cv: coefficient of variation, SD / mean, e.g. 0.6 for 60%. The median is 1.
    missing: share of values that are missing because they are too low to detect, among
    controls or without any change. Built-in tests fill in half of the lowest value measured;
    your own test sees NaN. Values that go missing by chance only cost people: see dropout.
    """

    spread = property(lambda self: self.cv)

    def __init__(self, cv, features=None, missing=0.0):
        super().__init__(features, cv=cv, missing=missing)
        require((self.cv > 0).all(), "cv must be positive")
        require(((self.missing >= 0) & (self.missing <= 0.9)).all(),
                "missing must be between 0 and 0.9, e.g. 0.2 for 20%")

    @classmethod
    def from_pilot(cls, table, groups=None, person=None, control=None):
        """Learn cv and correlations from a table of samples x features, all above zero.

        Leave values too low to detect as NaN. How many are missing is learned too.
        groups: one label per sample; differences between groups are removed first.
        control: the group whose share of missing values is the starting level in plan_comparison.
        person: who each sample is from, if everyone was measured twice, once in each group.
        """
        from . import pilot
        values, ids, index = pilot.read_table(table, groups, missing=True)
        pairs = pilot.pair_rows(table, groups, person)
        base = pilot.control_rows(groups, control, len(values))
        pilot.check_columns((values <= 0).any(0), ids,
                            f"{cls.__name__} needs values above zero; if zeros mean too low to detect, make them NaN")
        logs, lost = np.log(values), np.isnan(values)
        if lost.any():
            require(person is None, "with person, the pilot cannot have missing values; fill them in or "
                                    "drop the features")
            logs, sd = pilot.fill_low(logs, index, ids)
        residuals = pilot.remove_groups(logs, index)
        if not lost.any():
            sd = pilot.pooled_sd(residuals, index)
        pilot.check_variation(residuals, np.maximum(1, np.abs(logs).max(0)), ids)
        layer = cls(np.sqrt(np.expm1(sd**2)), ids or values.shape[1], lost[base].mean(0))
        layer.baseline_known = control is not None or (
            pilot.group_sums(lost, index) / pilot.group_sizes(index) == lost.mean(0)).all()
        layer.factor = pilot.correlation_factor(residuals)
        layer.learn_variance(sd**2, (len(values) - index.max() - 1) * (1 - lost.mean()), residuals, index)
        if pairs:
            layer.learn_pairs(logs, pairs, ids, 1)
        return layer

    def set_variance(self, variance):
        self.cv = np.sqrt(np.expm1(np.minimum(variance, 100)))     # 100 is beyond absurd

    def sample(self, z, rng=None, effect=1.0):
        """Turn standard normals (samples x features) into measurements."""
        sd = np.sqrt(np.log1p(self.cv**2))
        values = sd * z
        np.exp(values, out=values)
        values *= effect
        if self.missing.any():
            values[values < np.exp(sd * ndtri(self.missing))] = np.nan
        return values

    def fill(self, *tables):
        if not self.missing.any():
            return tables
        low = np.fmin.reduce([np.fmin.reduce(v.reshape(-1, v.shape[-1])) for v in tables]) / 2
        low = np.where(np.isnan(low), 1, low)
        return tuple(np.where(np.isnan(v), low, v) for v in tables)

    def for_test(self, values):
        return np.log(values)


class Counts(_Layer):
    """Counts of reads or molecules: RNA-seq genes, microbial taxa.

    mean: average count at your sequencing depth. dispersion: how much the true abundance
    varies between people, beyond counting noise; the variance is mean + dispersion * mean**2.
    Abundances follow a gamma distribution, or a log-normal one learned from a pilot.
    """

    counts = True
    log_var = None      # from a pilot: variance of the log abundance
    spread = property(lambda self: self.dispersion)

    def __init__(self, mean, dispersion, features=None):
        super().__init__(features, mean=mean, dispersion=dispersion)
        require((self.mean > 0).all(), "mean must be positive")
        require((self.dispersion > 0).all(),
                "dispersion must be positive: at 0 everyone has the same abundance, so there is "
                "nothing to correlate")

    @classmethod
    def from_pilot(cls, table, groups=None, depth=None, control=None, person=None):
        """Learn mean, dispersion and correlations from raw counts, samples x features.

        groups: one label per sample; differences between groups are removed first.
        depth: total reads per sample. Give it if the table holds only some of the features;
        otherwise the row sums are used, which needs at least 10 features.
        control: the group whose average is the starting level in plan_comparison.
        person: who each sample is from, if everyone was measured twice, once in each group.
        """
        from . import pilot
        y, ids, index = pilot.read_table(table, groups)
        pairs = pilot.pair_rows(table, groups, person)
        base = pilot.control_rows(groups, control, len(y))
        pilot.check_columns(((y < 0) | (y != np.round(y))).any(0), ids,
                            f"{cls.__name__} needs raw whole numbers, not proportions or normalised values")
        pilot.check_columns(y.sum(0) == 0, ids, "every count is zero; drop the features")
        require(depth is not None or y.shape[1] >= 10,
                "with fewer than 10 features the row sums say little about sequencing depth; "
                "give depth, the total reads per sample")
        pilot.check_order(table, depth, "depth")
        depth = y.sum(1) if depth is None else np.asarray(depth, float)
        require(depth.shape == (len(y),) and np.isfinite(depth).all() and (depth > 0).all(),
                "every sample needs a depth above zero, one per sample")
        s = (depth / depth.mean())[:, None]
        expected = s * pilot.group_sums(y, index) / pilot.group_sums(s, index)
        size = pilot.group_sizes(index)
        spread = ((y - expected)**2 * size / (size - 1)).sum(0)
        residuals = pilot.remove_groups(y / s, index)
        pilot.check_variation(residuals, (y / s).max(0), ids)
        # Below 0.01 there is no visible variation beyond counting noise.
        dispersion = np.maximum(0.01, (spread - expected.sum(0)) / (expected**2).sum(0))
        pilot.check_columns(y[base].sum(0) == 0, ids,
                            "every count is zero among the controls; drop the features")
        layer = cls._fitted(y[base].sum(0) / s[base].sum(), dispersion, ids or y.shape[1])
        layer.baseline_known = control is not None or index.max() == 0
        layer.factor = pilot.correlation_factor(residuals)
        # Tests see logs, and real abundances are closer to log-normal than to gamma: a gamma
        # with this dispersion made microbes vary twice as much on the log scale as they do.
        raw = np.log(y / s + 0.5)
        logs = pilot.remove_groups(raw, index)
        layer.noise = _counting_noise(y).mean(0)
        layer.learn_variance(pilot.pooled_sd(logs, index)**2, len(y) - index.max() - 1, logs, index)
        layer.set_variance(layer.pilot[0])
        if pairs:
            layer.learn_pairs(raw, pairs, ids, 1)
        return layer

    @classmethod
    def _fitted(cls, mean, dispersion, features):
        return cls(mean, dispersion, features)

    def set_variance(self, variance):
        self.log_var = np.clip(variance - self.noise, 0.005, 100)

    def _abundance(self, z):
        if self.log_var is None:
            return gamma.ppf(ndtr(z), 1 / self.dispersion, scale=self.mean * self.dispersion)
        # The limit is absurd, but a very rare variant can push someone there, and beyond the sampler.
        a = np.sqrt(self.log_var) * z
        a -= self.log_var / 2
        np.exp(a, out=a)
        a *= self.mean
        return np.minimum(1e15, a, out=a)

    def sample(self, z, rng, effect=1.0):
        """Turn standard normals (samples x features) into counts."""
        return rng.poisson(self._abundance(z) * effect).astype(float)

    def draw(self, n, rng, count_rng, effect):
        if self.log_var is not None:
            return super().draw(n, rng, count_rng, effect)
        # Independent features need no detour through normals: much faster.
        abundance = rng.gamma(1 / self.dispersion, self.mean * self.dispersion,
                              (n, self.n_features))
        return count_rng.poisson(abundance * effect).astype(float)

    def for_test(self, values):
        logs = values + 0.5
        return np.log(logs, out=logs)


class RNASeq(Counts):
    """Bulk RNA-seq read counts per gene. See Counts."""


class Microbiome(Counts):
    """Read counts per microbe, whose abundances vary log-normally.

    mean: average count at your sequencing depth. log_sd: SD of the natural log of the
    abundance between people; the typical microbe had 1.4 and 1.9 in two gut cohorts.
    absent: share of people who do not carry the microbe at all, whatever the depth. mean and
    log_sd then describe the carriers. A pilot has this in its log_sd already.
    compositional: True if these are all microbes, so that reads are shares of a fixed total and
    one that blooms makes the others look smaller. For plan_comparison.
    A dispersion will not do: a few extreme people decide it, and plans come out too small.
    """

    spread = property(lambda self: self.log_sd)

    def __init__(self, mean, log_sd, features=None, absent=0.0, compositional=False):
        _Layer.__init__(self, features, mean=mean, log_sd=log_sd, absent=absent)
        require(((self.absent >= 0) & (self.absent < 1)).all(), "absent must be at least 0 and below 1")
        self._set_compositional(compositional)
        require((self.mean > 0).all(), "mean must be positive")
        require((self.log_sd > 0).all(), "log_sd must be positive")
        self.log_var = self.log_sd**2

    shares = None       # from a pilot with compositional: each control's share of every microbe

    def _set_compositional(self, compositional):
        require(not compositional or self.n_features > 1,
                "compositional needs all microbes in the layer, not one")
        self.compositional = bool(compositional)
        if compositional:
            self.note = ("reads are shares of a total, so real changes shift the other microbes "
                         "too; finding those counts as false")

    @classmethod
    def from_pilot(cls, table, groups=None, depth=None, control=None, person=None,
                   compositional=False):
        """See Counts.from_pilot. compositional: the table holds all microbes, see Microbiome."""
        from . import pilot
        layer = super().from_pilot(table, groups, depth, control, person)
        layer._set_compositional(compositional)
        if compositional:
            y = np.asarray(table, float)[pilot.control_rows(groups, control, len(table))]
            y = y[y.sum(1) > 0]
            layer.shares = y / y.sum(1, keepdims=True)
        return layer

    @classmethod
    def _fitted(cls, mean, dispersion, features):
        return cls(mean, 1, features)       # from_pilot sets the spread next

    def _carried(self, shape, rng):
        return rng.random(shape) >= self.absent if self.absent.any() else 1.0

    def draw_pairs(self, n, rng, count_rng, effect, within):
        carried = self._carried((n, self.n_features), count_rng)
        return super().draw_pairs(n, rng, count_rng, effect, within, carried=carried)

    def sample(self, z, rng, effect=1.0, carried=None):
        before = self._abundance(z) * (self._carried(z.shape, rng) if carried is None else carried)
        after = before * effect
        if self.compositional:      # people already differ in shares; only the change is new
            old, new = before.sum(1), after.sum(1)
            grown = np.where(old > 0, new, 1) / np.where(old > 0, old, 1)
            if self.shares is not None:
                # Shares are not log-normal: common microbes are common in nearly everyone. So
                # take how much people's totals grow from the pilot's, keeping who grows most.
                real = self.shares @ np.broadcast_to(effect, (self.n_features,))
                grown[np.argsort(grown)] = np.sort(rng.choice(real, len(grown)))
            after = after / np.where(grown > 0, grown, 1)[:, None]
        return rng.poisson(after).astype(float)

    def set_variance(self, variance):
        super().set_variance(variance)
        self.log_sd = np.sqrt(self.log_var)


class SingleCell(Counts):
    """Single-cell RNA-seq of one cell type, summed per donor. n counts donors, not cells.

    mean: average count per cell. dispersion: how much donors differ, as in Counts.
    cells: cells of this type per donor, or a list of numbers that donors had in a similar study.
    Donors with few cells cost more than those with many bring, so a list counts as its
    harmonic mean, which is below the average.
    cell_dispersion: how much the cells of a donor differ beyond counting noise. The typical
    gene had about 0.5 in blood cells. Zeros need no extra care: they come from low counts.
    """

    def __init__(self, mean, dispersion, cells, cell_dispersion=0.5, features=None):
        cells = self._typical(cells)
        _Layer.__init__(self, features, mean=mean, dispersion=dispersion,
                        cell_dispersion=cell_dispersion)
        require((self.dispersion >= 0).all() and (self.cell_dispersion >= 0).all(),
                "dispersion and cell_dispersion cannot be negative")
        of_donors, self.cells = self.dispersion, float(cells)
        # The average of many cells: their differences shrink, those between donors do not.
        super().__init__(self.mean * cells, of_donors + self.cell_dispersion / cells,
                         self.ids or self.n_features)
        self._of_donors = of_donors / self.dispersion

    @property
    def steady(self):
        """From a pilot, whose variance is redrawn for every study, so work it out each time."""
        return self._of_donors if self.log_var is None else 1 - self.extra / self.log_var

    note = property(lambda self: f"n counts donors, each with {self.cells:.0f} cells of this type")

    @staticmethod
    def _typical(cells):
        cells = np.atleast_1d(np.asarray(cells, float))
        require(cells.ndim == 1 and cells.size and np.isfinite(cells).all() and (cells >= 1).all(),
                "cells, per donor, must be a number of at least 1, or a list of them")
        return float(1 / np.mean(1 / cells))

    @classmethod
    def from_pilot(cls, table, donor, groups=None, depth=None, control=None, cells=None,
                   features=None):
        """Learn from raw counts of one cell type, cells x genes; may be a scipy sparse matrix.

        donor: who each cell is from. groups, control: as in Counts, one label per cell. If
        every donor has cells in both of two groups, the layer is for paired=True.
        depth: total reads per cell; needed if the table holds only some of the genes.
        cells: per donor in the study you plan, if not as in the pilot; a number or a list.
        features: gene names, for a table without column names.
        """
        from . import pilot
        y, who, visit, person, depth, ids = pilot.read_cells(table, donor, groups, depth, features)
        sums, total, phi, share, uneven, held = pilot.sum_cells(y, who, depth)
        layer = super().from_pilot(pilot.Named(sums, ids), visit, total, control, person)
        cells = cls._typical(held if cells is None else cells)
        layer.cells, layer.cell_dispersion = cells, phi
        layer.mean = layer.mean * cells / held.mean()
        layer.noise = layer.noise + phi * share
        layer.extra = phi * uneven / cells
        variance = layer.pilot[0]
        layer.set_variance(variance) if person is None else layer._set_parts(variance)
        return layer

    @classmethod
    def _fitted(cls, mean, dispersion, features):
        return cls(mean, dispersion, 1, 0, features)

    def set_variance(self, variance):
        super().set_variance(variance)
        self.log_var = self.log_var + self.extra


class Metabolomics(LogNormal):
    """Metabolite levels or intensities, not logs (for logs use Normal). See LogNormal."""


class Proteomics(LogNormal):
    """Protein levels or intensities, not logs (for logs use Normal). See LogNormal."""


class Binary(_Layer):
    """Yes or no: mutation, carriage. For plan_comparison only.

    p: share of yes among controls, e.g. 0.2 for 20%.
    """

    effect_name = "odds_ratio"

    def __init__(self, p, features=None):
        super().__init__(features, p=p)
        require(((self.p > 0) & (self.p < 1)).all(), "p must be between 0 and 1, e.g. 0.2 for 20%")

    @classmethod
    def from_pilot(cls, table, groups=None, control=None):
        """Learn p from a table of 0 and 1, samples x features. Features stay independent.

        groups, control: one label per sample, and which label marks the controls.
        """
        from . import pilot
        y, ids, index = pilot.read_table(table, groups)
        base = pilot.control_rows(groups, control, len(y))
        pilot.check_columns(((y != 0) & (y != 1)).any(0), ids, "Binary needs only 0 and 1")
        p = y[base].mean(0)
        pilot.check_columns((p == 0) | (p == 1), ids,
                            "everyone (among the controls, if given) has the same answer, which "
                            "says too little about p; drop the features or give p yourself")
        layer = cls(p, ids or y.shape[1])
        layer.baseline_known, layer.learned = control is not None or index.max() == 0, True
        return layer

    def share(self, effect):
        """Share of yes after multiplying the odds."""
        return effect * self.p / (1 - self.p + effect * self.p)

    def sample(self, z, rng=None, effect=1.0):
        return (z < ndtri(self.share(effect))).astype(float)


class Genotype(_Layer):
    """Copies of the rarer allele: 0, 1 or 2. For plan_correlation, as the first layer.

    maf: minor allele frequency, e.g. 0.3. Variants are independent of each other, so leave out
    those inherited together, and people are unrelated.
    """

    drives = linear = True

    def __init__(self, maf, features=None):
        super().__init__(features, maf=maf)
        require(((self.maf > 0) & (self.maf <= 0.5)).all(), "maf must be above 0 and at most 0.5")
        self.scale = np.sqrt(2 * self.maf * (1 - self.maf))

    @classmethod
    def from_pilot(cls, table):
        """Learn maf from a table of 0, 1 and 2, samples x variants."""
        from . import pilot
        y, ids, _ = pilot.read_table(table, None)
        pilot.check_columns(~np.isin(y, (0, 1, 2)).all(0), ids, "Genotype needs copies: 0, 1 or 2")
        pilot.check_columns(np.ptp(y, axis=0) == 0, ids,
                            "everyone has the same genotype; drop the variants")
        share = y.mean(0) / 2
        layer = cls(np.minimum(share, 1 - share), ids or y.shape[1])
        layer.learned = True
        return layer

    def normals(self, n, rng):
        """Not normal, but with mean 0 and SD 1, which is all that linear links need."""
        return (rng.binomial(2, self.maf, (n, self.n_features)) - 2 * self.maf) / self.scale

    def sample(self, z, rng=None):
        return np.rint(z * self.scale + 2 * self.maf)
