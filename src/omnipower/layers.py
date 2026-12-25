"""What one kind of measurement looks like."""

from copy import copy
from numbers import Integral

import numpy as np
from scipy.special import ndtr, ndtri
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


class _Layer:
    """Features sharing a distribution. Parameters are scalars or one per feature.

    features: how many, or a list of unique IDs.
    """

    counts = False
    factor = None   # from a pilot: (F, shrink), see pilot.correlation_factor
    pilot = None    # from a pilot: (variances, their df, prior df, typical variance)
    between = within = None     # from a pilot of people measured twice, see learn_pairs
    noise = 0.0     # part of the pilot's variances that sample() adds by itself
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

    def normals(self, n, rng):
        """Standard normals (samples x features), correlated as in the pilot."""
        if self.factor is None:
            return rng.standard_normal((n, self.n_features))
        f, shrink = self.factor
        shared = rng.standard_normal((n, len(f))) @ f
        return np.sqrt(1 - shrink) * shared + np.sqrt(shrink) * rng.standard_normal(shared.shape)

    def learn_variance(self, variance, df):
        """Remember how well the pilot knows each feature's variance."""
        prior = variance_prior(variance, df) if len(variance) > 1 else (0.0, 0.0)
        self.pilot = variance, df, *prior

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
        self.learn_variance(visit, len(change) - 1)
        self._set_parts(visit)

    def _set_parts(self, visit):
        if self.counts:     # some real change must remain once counting noise is taken out
            visit = np.maximum(visit - self.noise, 0.0025) + self.noise
        self.set_variance(self.between + visit)
        self.within = self.between / (self.between + visit - self.noise)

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
        layer = copy(self)
        layer.set_variance(variance) if self.between is None else layer._set_parts(variance)
        return layer

    def draw_pairs(self, n, rng, count_rng, effect, within):
        """The same people twice, changed by effect the first time. within: correlation
        between a person's two underlying values."""
        same = self.normals(n, rng)
        first, second = (np.sqrt(within) * same + np.sqrt(1 - within) * self.normals(n, rng)
                         for _ in range(2))
        return self.sample(first, count_rng, effect), self.sample(second, count_rng)

    def draw(self, n, rng, count_rng, effect):
        """People (samples x features) whose features are changed by effect."""
        return self.sample(self.normals(n, rng), count_rng, effect)

    def correlation(self, i):
        """Correlation of every feature with features i."""
        own = np.zeros((self.n_features, len(i)))
        if self.factor is not None:
            f, shrink = self.factor
            own = (1 - shrink) * (f.T @ f[:, i])
        own[i, np.arange(len(i))] = 1
        return own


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
        layer.learn_variance(sd**2, len(values) - index.max() - 1)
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
    """

    spread = property(lambda self: self.cv)

    def __init__(self, cv, features=None):
        super().__init__(features, cv=cv)
        require((self.cv > 0).all(), "cv must be positive")

    @classmethod
    def from_pilot(cls, table, groups=None, person=None):
        """Learn cv and correlations from a table of samples x features, all above zero.

        groups: one label per sample; differences between groups are removed first.
        person: who each sample is from, if everyone was measured twice, once in each group.
        """
        from . import pilot
        values, ids, index = pilot.read_table(table, groups)
        pairs = pilot.pair_rows(table, groups, person)
        pilot.check_columns((values <= 0).any(0), ids,
                            f"{cls.__name__} needs values above zero; fill in zeros or drop the features")
        logs = np.log(values)
        residuals = pilot.remove_groups(logs, index)
        sd = pilot.pooled_sd(residuals, index)
        pilot.check_variation(residuals, np.maximum(1, np.abs(logs).max(0)), ids)
        layer = cls(np.sqrt(np.expm1(sd**2)), ids or values.shape[1])
        layer.factor = pilot.correlation_factor(residuals)
        layer.learn_variance(sd**2, len(values) - index.max() - 1)
        if pairs:
            layer.learn_pairs(logs, pairs, ids, 1)
        return layer

    def set_variance(self, variance):
        self.cv = np.sqrt(np.expm1(np.minimum(variance, 100)))     # 100 is beyond absurd

    def sample(self, z, rng=None, effect=1.0):
        """Turn standard normals (samples x features) into measurements."""
        return np.exp(np.sqrt(np.log1p(self.cv**2)) * z) * effect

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
        layer.learn_variance(pilot.pooled_sd(logs, index)**2, len(y) - index.max() - 1)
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
        return self.mean * np.exp(np.sqrt(self.log_var) * z - self.log_var / 2)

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
        return np.log(values + 0.5)


class RNASeq(Counts):
    """Bulk RNA-seq read counts per gene. See Counts."""


class Microbiome(Counts):
    """Read counts per microbe, whose abundances vary log-normally.

    mean: average count at your sequencing depth. log_sd: SD of the natural log of the
    abundance between people; the typical microbe had 1.4 and 1.9 in two gut cohorts.
    A dispersion will not do: a few extreme people decide it, and plans come out too small.
    """

    spread = property(lambda self: self.log_sd)

    def __init__(self, mean, log_sd, features=None):
        _Layer.__init__(self, features, mean=mean, log_sd=log_sd)
        require((self.mean > 0).all(), "mean must be positive")
        require((self.log_sd > 0).all(), "log_sd must be positive")
        self.log_var = self.log_sd**2

    @classmethod
    def _fitted(cls, mean, dispersion, features):
        return cls(mean, 1, features)       # from_pilot sets the spread next

    def set_variance(self, variance):
        super().set_variance(variance)
        self.log_sd = np.sqrt(self.log_var)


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
        layer.baseline_known = control is not None or index.max() == 0
        return layer

    def share(self, effect):
        """Share of yes after multiplying the odds."""
        return effect * self.p / (1 - self.p + effect * self.p)

    def sample(self, z, rng=None, effect=1.0):
        return (z < ndtri(self.share(effect))).astype(float)
