"""What one kind of measurement looks like."""

from collections.abc import Sequence
from copy import copy
from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_triangular
from scipy.sparse import sparray, spmatrix
from scipy.special import ndtr, ndtri, stdtrit
from scipy.stats import gamma, poisson

from . import references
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


def number(v):
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2g}"


class _Layer:
    """Features sharing a distribution. Parameters are scalars or one per feature.

    features: how many, or a list of unique IDs.
    """

    noun = "feature"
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
    source = None   # the public study behind the numbers, see references.py
    reads = None    # per person, if known
    folds = None    # PolygenicScore: trained on the participants themselves, by cross-validation
    chosen = ()     # names of numbers that the user set on top of a pilot or public study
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

    units = {}      # what to add to a number when printing it

    def _shown(self):
        """The numbers that describe each feature."""
        shown = {k: getattr(self, k, None) for k in
                 ("mean", "sd", "cv", "p", "maf", "dispersion", "log_sd", "missing", "absent")}
        return {k: v for k, v in shown.items() if v is not None and (v.any() or k in ("mean", "sd"))}

    def __repr__(self):
        """One feature or many, all alike or not, and from where."""
        n, shown = self.n_features, self._shown()
        text = f"{type(self).__name__}: {n:,} feature" + "s" * (n > 1)
        if self.ids and n <= 5:
            text += f" ({', '.join(self.ids)})"
        if self.pilot is not None or self.learned:
            text += " from a pilot"
        if n > 1:
            alike = all(np.ptp(v) == 0 for v in shown.values())
            text += ", identical parameters" if alike else ", individual parameters"
        if self.source is not None:
            ref = self.source
            text += f"\n  source: {ref.name}, {ref.tissue}, {ref.people} participants ({ref.who})"
        for name, v in shown.items():
            text += f"\n  {name}: " + (number(v.flat[0]) if np.ptp(v) == 0 else
                                      f"{number(v.min())} to {number(v.max())}, median {number(np.median(v))}")
            text += self.units.get(name, "")
        return text

    def describe(self):
        """The numbers behind this layer, for a record of a plan. No person's values."""
        names = ("mean", "sd", "cv", "missing", "dispersion", "log_sd", "log_var", "absent", "p", "maf",
                 "reads", "cells", "cell_dispersion", "compositional", "between", "within")
        return {"layer": type(self).__name__, "features": self.n_features, "ids": self.ids,
                "from_pilot": self.pilot is not None or self.learned,
                "reference": self.source and self.source.name} | {
                    k: getattr(self, k) for k in names if getattr(self, k, None) is not None}

    @property
    def notes(self):
        """What every result on this layer should say."""
        notes = () if self.note is None else (self.note,)
        if self.source is not None:
            # Measured by validation/references.py.
            notes += (f"the variation is taken from {self.source.name}, a study by another lab. Plans from "
                      "two labs' studies of the same tissue typically differed 1.6-fold: compare several "
                      "studies, and measure participants of your own if possible",)
        return notes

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

    def variances(self, effect):
        """Of cases changed by effect and of controls, in units of their average."""
        return 1, 1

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
    """Normally distributed values, such as test scores or log-transformed data.

    Args:
        mean: Average of the controls: one value, or one per feature. It does not affect the power.
        sd: Standard deviation between participants of the same group: one value, or one per feature. Effects
            are given in SDs, so a single value does not affect the power either.
        features: Number of features, or a list of their names. Defaults to the number of values given: one,
            unless a list was given.

    Examples:
        >>> import omnipower as op
        >>> scores = op.Normal(features=["memory", "attention"])
        >>> study = op.plan_comparison(scores, cohens_ds={"memory": 0.5}, correction="bonferroni")
        >>> study.estimate_sample_size(method="formula").n
        78
    """

    effect_name, no_effect = "cohens_d", 0.0
    spread = property(lambda self: self.sd)

    def __init__(self, mean: float | ArrayLike = 0.0, sd: float | ArrayLike = 1.0,
                 features: int | Sequence[str] | None = None) -> None:
        super().__init__(features, mean=mean, sd=sd)
        require((self.sd > 0).all(), "sd must be positive")

    @classmethod
    def from_pilot(cls, table: ArrayLike, groups: ArrayLike | None = None,
                   person: ArrayLike | None = None) -> Self:
        """Estimate the variation of each feature, and the correlations between features, from a pilot.

        Args:
            table: Numbers without missing values, with samples in rows and features in columns: a pandas table,
                whose column names become the feature names, or a numpy array. At least 4 samples.
            groups: One label per sample, in row order, such as `["patient", "control", ...]`. Specify it
                whenever the pilot contains more than one group: differences between groups are then removed and
                not counted as variation.
            person: Participant of each sample, one label per sample, if every participant was measured twice;
                `groups` then gives the visit. The correlation between a person's two measurements is estimated,
                and the layer is for `plan_comparison(..., paired=True)`.

        Returns:
            A layer with an individual average and SD for every feature.

        Raises:
            ValueError: If the table is not suitable for this layer. The message names the columns.

        Examples:
            >>> import numpy as np
            >>> import omnipower as op
            >>> table = np.random.default_rng(0).normal(size=(20, 3))
            >>> scores = op.Normal.from_pilot(table, groups=["patient", "control"] * 10)
            >>> study = op.plan_comparison(scores, cohens_d=1, changed_fraction=1)
            >>> print(f"{study.estimate_power(n=20).power:.0%}")
            86%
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
    """Positive, right-skewed values, where a few participants have much higher levels than the rest.

    `Metabolomics` and `Proteomics` are the same layer under the name of the data type. The median is 1, because
    the unit does not affect the power. For log-transformed data use `Normal`.

    Args:
        cv: Coefficient of variation between participants of the same group: standard deviation / mean, before
            taking logs. 0.6 means 60%. One value for all features, or a list with one value per feature. It
            must be measured between participants, not between repeated runs of one pooled sample, which reflect
            only the precision of the instrument.
        features: Number of features, or a list of their names. Defaults to the number of values given: one,
            unless a list was given.
        missing: Proportion of values below the detection limit among controls, from 0 to 0.9. One value for all
            features, or a list with one value per feature. The built-in tests replace these values with half of
            the lowest measured value; a custom test receives NaN. For values missing at random, use `dropout`
            in the plan instead.

    Examples:
        >>> import omnipower as op
        >>> hormone = op.LogNormal(cv=0.6)
        >>> op.plan_comparison(hormone, fold_change=1.5).estimate_sample_size(method="formula").n
        31
    """

    spread = property(lambda self: self.cv)

    def __init__(self, cv: float | ArrayLike, features: int | Sequence[str] | None = None,
                 missing: float | ArrayLike = 0.0) -> None:
        super().__init__(features, cv=cv, missing=missing)
        require((self.cv > 0).all(), "cv must be positive")
        require(((self.missing >= 0) & (self.missing <= 0.9)).all(),
                "missing must be between 0 and 0.9, e.g. 0.2 for 20%")

    @classmethod
    def from_pilot(cls, table: ArrayLike, groups: ArrayLike | None = None,
                   person: ArrayLike | None = None, control: str | None = None) -> Self:
        """Estimate the variation of each feature, the correlations between features, and the proportion of
        missing values from a pilot.

        Args:
            table: Levels above zero, not logs, with samples in rows and features in columns: a pandas table,
                whose column names become the feature names, or a numpy array. At least 4 samples. Values below
                the detection limit must be missing (NaN), not zero.
            groups: One label per sample, in row order, such as `["patient", "control", ...]`. Specify it
                whenever the pilot contains more than one group: differences between groups are then removed and
                not counted as variation.
            person: Participant of each sample, one label per sample, if every participant was measured twice;
                `groups` then gives the visit. The correlation between a person's two measurements is estimated,
                and the layer is for `plan_comparison(..., paired=True)`.
            control: With `groups`: the label of the controls. Required by `plan_comparison` if values are
                missing, because the proportion among controls is the baseline.

        Returns:
            A layer with an individual `cv` and `missing` for every feature.

        Raises:
            ValueError: If the table is not suitable for this layer. The message names the columns.

        Examples:
            >>> import numpy as np
            >>> import omnipower as op
            >>> table = np.random.default_rng(0).lognormal(sigma=0.5, size=(20, 30))
            >>> group = ["patient"] * 10 + ["control"] * 10
            >>> levels = op.LogNormal.from_pilot(table, groups=group)
            >>> study = op.plan_comparison(levels, fold_change=2, changed_fraction=0.1)
            >>> print(f"{study.estimate_power(n=20, simulations=200).power:.0%}")
            95%
        """
        from . import pilot
        values, ids, index = pilot.read_table(table, groups, missing=True)
        pairs = pilot.pair_rows(table, groups, person)
        base = pilot.control_rows(groups, control, len(values))
        pilot.check_columns((values <= 0).any(0), ids,
                            f"{cls.__name__} requires values above zero; if zeros are values below the "
                            "detection limit, replace them with NaN")
        logs, lost = np.log(values), np.isnan(values)
        if lost.any():
            require(person is None, "a pilot with person cannot have missing values; impute them or drop the "
                                    "features")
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

    @classmethod
    def from_reference(cls, study: str) -> Self:
        """Take the parameters of every feature from a public study, when no pilot data is available.

        Studies from different labs can differ considerably: compare several, and measure participants of your
        own if possible. Unlike `from_pilot`, this does not include correlations between features.

        Args:
            study: Name of the study, as shown by `list_references`.

        Returns:
            A layer with the study's `cv` and `missing` for every feature, equivalent to specifying them
            directly.

        Raises:
            ValueError: If the study is not available for this layer. The message lists those that are.

        Examples:
            >>> import omnipower as op
            >>> proteins = op.Proteomics.from_reference("Bader2020")
            >>> print(proteins)
            Proteomics: 856 features, individual parameters
              source: Bader2020, spinal fluid, 197 participants (Alzheimer's patients and controls)
              cv: 0.14 to 13, median 0.37
              missing: 0 to 0.23, median 0.0092
            >>> study = op.plan_comparison(proteins, fold_change=1.5)
            >>> print(f"{study.estimate_power(n=50, simulations=50).power:.0%}")
            88%
        """
        source, numbers = references.load(cls, study)
        layer = cls(**numbers)
        layer.source = source
        return layer

    def set_variance(self, variance):
        self.cv = np.sqrt(np.expm1(np.minimum(variance, 100)))     # the limit avoids overflow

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
    """Counts of reads or molecules, such as genes in RNA-seq. `RNASeq` is the same layer under another name.

    For microbes use `Microbiome`: a published dispersion gives sample sizes that are too small.

    Args:
        mean: Average count of a feature at the planned sequencing depth, among controls. One value for all
            features, or a list with one value per feature.
        dispersion: Variation of the true abundance between participants, beyond counting noise: the variance of
            the counts is mean + dispersion * mean**2. edgeR and DESeq2 report it for similar datasets. One
            value for all features, or a list with one value per feature.
        features: Number of features, or a list of their names. Defaults to the number of values given: one,
            unless a list was given.

    Examples:
        >>> import omnipower as op
        >>> gene = op.Counts(mean=50, dispersion=0.3)
        >>> op.plan_comparison(gene, fold_change=1.5).estimate_sample_size(method="formula").n
        37
    """

    counts = True
    log_var = None      # from a pilot: variance of the log abundance
    spread = property(lambda self: self.dispersion)

    def __init__(self, mean: float | ArrayLike, dispersion: float | ArrayLike,
                 features: int | Sequence[str] | None = None) -> None:
        super().__init__(features, mean=mean, dispersion=dispersion)
        require((self.mean > 0).all(), "mean must be positive")
        require((self.dispersion > 0).all(),
                "dispersion must be positive: at 0 the true abundance does not vary, so there is nothing to "
                "correlate")

    @classmethod
    def from_pilot(cls, table: ArrayLike, groups: ArrayLike | None = None, depth: ArrayLike | None = None,
                   control: str | None = None, person: ArrayLike | None = None) -> Self:
        """Estimate the average and variation of each feature, and the correlations between features, from a
        pilot.

        Args:
            table: Raw counts, not proportions or normalised values, with samples in rows and features in
                columns: a pandas table, whose column names become the feature names, or a numpy array. At least
                4 samples.
            groups: One label per sample, in row order, such as `["patient", "control", ...]`. Specify it
                whenever the pilot contains more than one group: differences between groups are then removed and
                not counted as variation.
            depth: Total reads per sample, one number each. Required if the table contains only some of the
                features. Defaults to the row sums.
            control: With `groups`: the label of the controls. Required by `plan_comparison`, because the
                average of the controls is the baseline.
            person: Participant of each sample, one label per sample, if every participant was measured twice;
                `groups` then gives the visit. The correlation between a person's two measurements is estimated,
                and the layer is for `plan_comparison(..., paired=True)`.

        Returns:
            A layer with an individual average and variation for every feature.

        Raises:
            ValueError: If the table is not suitable for this layer. The message names the columns.

        Examples:
            >>> import numpy as np
            >>> import omnipower as op
            >>> counts = np.random.default_rng(0).negative_binomial(5, 0.05, size=(20, 30))
            >>> group = ["patient"] * 10 + ["control"] * 10
            >>> genes = op.RNASeq.from_pilot(counts, groups=group, control="control")
            >>> study = op.plan_comparison(genes, fold_change=2, changed_fraction=0.1)
            >>> print(f"{study.estimate_power(n=20, simulations=200).power:.0%}")
            98%
        """
        from . import pilot
        y, ids, index = pilot.read_table(table, groups)
        pairs = pilot.pair_rows(table, groups, person)
        base = pilot.control_rows(groups, control, len(y))
        pilot.check_columns(((y < 0) | (y != np.round(y))).any(0), ids,
                            f"{cls.__name__} requires raw counts (whole numbers), not proportions or "
                            "normalised values")
        pilot.check_columns(y.sum(0) == 0, ids, "every count is zero; drop the features")
        require(depth is not None or y.shape[1] >= 10,
                "with fewer than 10 features the row sums do not reflect the sequencing depth; specify "
                "depth, the total reads per sample")
        pilot.check_order(table, depth, "depth")
        depth = y.sum(1) if depth is None else np.asarray(depth, float)
        require(depth.shape == (len(y),) and np.isfinite(depth).all() and (depth > 0).all(),
                "every sample requires a depth above zero, one per sample")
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
    def from_reference(cls, study: str, reads: float | None = None) -> Self:
        """Take the parameters of every feature from a public study, when no pilot data is available.

        Studies from different labs can differ considerably: compare several, and measure participants of your
        own if possible. Unlike `from_pilot`, this does not include correlations between features.

        Args:
            study: Name of the study, as shown by `list_references`.
            reads: Reads per participant in the planned study, such as `30e6`. Defaults to the number in the
                public study.

        Returns:
            A layer with the study's average and variation for every feature, equivalent to specifying them
            directly.

        Raises:
            ValueError: If the study is not available for this layer. The message lists those that are.

        Examples:
            >>> import omnipower as op
            >>> genes = op.RNASeq.from_reference("SRP071965", reads=30e6)
            >>> print(genes)
            RNASeq: 21,109 features, individual parameters
              source: SRP071965, blood, 74 participants (healthy teenagers)
              mean: 9.4 to 248,272, median 306
              dispersion: 0.005 to 3.6, median 0.068
            >>> study = op.plan_comparison(genes, fold_change=1.5)
            >>> print(f"{study.estimate_power(n=20, simulations=10).power:.0%}")
            72%
        """
        source, numbers = references.load(cls, study)
        if reads is not None:
            require(np.ndim(reads) == 0 and 0 < reads < np.inf, "reads must be a number above zero, such as 30e6")
            numbers["mean"] *= reads / source.reads
        layer = cls(**numbers)
        layer.source, layer.reads = source, float(reads or source.reads)
        layer.chosen = () if reads is None else ("reads",)
        return layer

    @classmethod
    def _fitted(cls, mean, dispersion, features):
        return cls(mean, dispersion, features)

    def set_variance(self, variance):
        self.log_var = np.clip(variance - self.noise, 0.005, 100)

    def _abundance(self, z):
        if self.log_var is None:
            return gamma.ppf(ndtr(z), 1 / self.dispersion, scale=self.mean * self.dispersion)
        # The limit is the largest mean that the Poisson sampler is given; very rare variants can exceed it.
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
    """A bulk RNA-seq dataset: read counts of one or more genes, as expected in controls.

    An object represents a whole dataset, not one participant or one sample. Its parameters describe each gene
    across participants. A single value applies to every gene and is suitable only for a rough estimate;
    `from_pilot` estimates individual values.

    Args:
        mean: Average count of a feature at the planned sequencing depth, among controls. One value for all
            features, or a list with one value per feature.
        dispersion: Variation of the true abundance between participants, beyond counting noise: the variance of
            the counts is mean + dispersion * mean**2. edgeR and DESeq2 report it for similar datasets. One
            value for all features, or a list with one value per feature.
        features: Number of features, or a list of their names. Defaults to the number of values given: one,
            unless a list was given.

    Examples:
        >>> import omnipower as op
        >>> gene = op.RNASeq(mean=50, dispersion=0.3)
        >>> op.plan_comparison(gene, fold_change=1.5).estimate_sample_size(method="formula").n
        37
    """

    noun = "gene"


class Microbiome(Counts):
    """A microbiome dataset: read counts of one or more microbes, as expected in controls.

    An object represents a whole dataset, not one participant or one sample. Its parameters describe each
    microbe across participants. A single value applies to every microbe and is suitable only for a rough
    estimate; `from_pilot` estimates individual values.

    Microbial abundances vary far more between participants than gene expression does. A dispersion describes
    this poorly, because it is dominated by a few extreme participants, and gives sample sizes that are too
    small. This layer therefore uses `log_sd` instead.

    Args:
        mean: Average count of a microbe at the planned sequencing depth, among the controls who carry it. One
            value for all microbes, or a list with one value per microbe.
        log_sd: Variation between carriers: standard deviation of the natural log of the abundance. The typical
            microbe had 1.4 and 1.9 in two gut cohorts. One value for all microbes, or a list with one value per
            microbe.
        features: Number of features, or a list of their names. Defaults to the number of values given: one,
            unless a list was given.
        absent: Proportion of participants who do not carry the microbe, regardless of sequencing depth: at
            least 0 and below 1. One value for all microbes, or a list with one value per microbe. In a layer
            from a pilot, this is already part of the variation.
        compositional: `True` if the layer contains all microbes of a sample. Reads are proportions of a fixed
            total, so an increase in one microbe lowers the others, and detecting these counts as a false
            finding. Only for `plan_comparison`.

    Examples:
        >>> import omnipower as op
        >>> microbes = op.Microbiome(mean=1000, log_sd=1.5, features=100)
        >>> study = op.plan_comparison(microbes, fold_change=4)
        >>> print(f"{study.estimate_power(n=40, simulations=100).power:.0%}")
        82%
    """

    noun = "microbe"

    spread = property(lambda self: self.log_sd)

    def __init__(self, mean: float | ArrayLike, log_sd: float | ArrayLike,
                 features: int | Sequence[str] | None = None, absent: float | ArrayLike = 0.0,
                 compositional: bool = False) -> None:
        _Layer.__init__(self, features, mean=mean, log_sd=log_sd, absent=absent)
        require(((self.absent >= 0) & (self.absent < 1)).all(), "absent must be at least 0 and below 1")
        self._set_compositional(compositional)
        require((self.mean > 0).all(), "mean must be positive")
        require((self.log_sd > 0).all(), "log_sd must be positive")
        self.log_var = self.log_sd**2

    shares = None       # from a pilot with compositional: each control's share of every microbe

    def _set_compositional(self, compositional):
        require(not compositional or self.n_features > 1,
                "compositional requires all microbes in the layer, not one")
        self.compositional = bool(compositional)
        if compositional:
            self.note = ("compositional data: real changes also shift the proportions of the other microbes, "
                         "and detecting these counts as a false finding")

    @classmethod
    def from_pilot(cls, table: ArrayLike, groups: ArrayLike | None = None, depth: ArrayLike | None = None,
                   control: str | None = None, person: ArrayLike | None = None,
                   compositional: bool = False) -> Self:
        """Estimate the average and variation of each microbe, and the correlations between microbes, from a
        pilot.

        Args:
            table: Raw counts, not proportions or normalised values, with samples in rows and features in
                columns: a pandas table, whose column names become the feature names, or a numpy array. At least
                4 samples.
            groups: One label per sample, in row order, such as `["patient", "control", ...]`. Specify it
                whenever the pilot contains more than one group: differences between groups are then removed and
                not counted as variation.
            depth: Total reads per sample, one number each. Required if the table contains only some of the
                features. Defaults to the row sums.
            control: With `groups`: the label of the controls. Required by `plan_comparison`, because the
                average of the controls is the baseline.
            person: Participant of each sample, one label per sample, if every participant was measured twice;
                `groups` then gives the visit. The correlation between a person's two measurements is estimated,
                and the layer is for `plan_comparison(..., paired=True)`.
            compositional: `True` if the table contains all microbes, so that an increase in one lowers the
                proportions of the others. Only for `plan_comparison`.

        Returns:
            A layer with an individual average and variation for every microbe.

        Raises:
            ValueError: If the table is not suitable for this layer. The message names the columns.

        Examples:
            >>> import numpy as np
            >>> import omnipower as op
            >>> rng = np.random.default_rng(0)
            >>> counts = rng.poisson(rng.lognormal(5, 1.2, size=(30, 20)))
            >>> microbes = op.Microbiome.from_pilot(counts)
            >>> study = op.plan_comparison(microbes, fold_change=4, changed_fraction=0.1)
            >>> print(f"{study.estimate_power(n=15, simulations=200).power:.0%}")
            66%
        """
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
    """A single-cell RNA-seq dataset of one cell type, with the counts summed over the cells of each donor
    (pseudobulk).

    An object represents a whole dataset, not one participant or one sample. Its parameters describe each gene
    across participants. A single value applies to every gene and is suitable only for a rough estimate;
    `from_pilot` estimates individual values.

    `n` in a plan is the number of donors, not cells: additional cells from the same donor do not replace
    additional donors.

    Args:
        mean: Average count of a gene per cell, among controls. One value for all genes, or a list with one
            value per gene.
        dispersion: Variation between donors, beyond counting noise and differences between their cells; see
            `Counts`. One value for all genes, or a list with one value per gene.
        cells: Cells of this type per donor. A list of the numbers per donor in a similar study, such as `[30,
            85, 140]`, is more accurate than their average: donors with few cells reduce the power more than
            donors with many cells increase it.
        cell_dispersion: Variation between the cells of one donor, beyond counting noise. 0.5 was typical for
            genes in blood. One value for all genes, or a list with one value per gene.
        features: Number of features, or a list of their names. Defaults to the number of values given: one,
            unless a list was given.

    Examples:
        >>> import omnipower as op
        >>> b_cells = op.SingleCell(mean=0.5, dispersion=0.1, cells=[30, 85, 140])
        >>> op.plan_comparison(b_cells, fold_change=1.5).estimate_sample_size(method="formula").n
        16
    """

    noun = "gene"

    def __init__(self, mean: float | ArrayLike, dispersion: float | ArrayLike, cells: float | ArrayLike,
                 cell_dispersion: float | ArrayLike = 0.5,
                 features: int | Sequence[str] | None = None) -> None:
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

    units = {"mean": " per cell"}

    def _shown(self):       # as given: per cell, and how much donors differ apart from their cells
        return {"mean": self.mean / self.cells, "dispersion": self.dispersion * self._of_donors,
                "cells": np.array([self.cells]), "cell_dispersion": np.asarray(self.cell_dispersion)}

    note = property(lambda self: f"n is the number of donors, each with {self.cells:.0f} cells of this type")

    @staticmethod
    def _typical(cells):
        cells = np.atleast_1d(np.asarray(cells, float))
        require(cells.ndim == 1 and cells.size and np.isfinite(cells).all() and (cells >= 1).all(),
                "cells, per donor, must be a number of at least 1, or a list of them")
        return float(1 / np.mean(1 / cells))

    @classmethod
    def from_pilot(cls, table: ArrayLike | sparray | spmatrix, donor: ArrayLike,
                   groups: ArrayLike | None = None, depth: ArrayLike | None = None,
                   control: str | None = None, cells: float | ArrayLike | None = None,
                   features: Sequence[str] | None = None) -> Self:
        """Estimate the variation between donors and between their cells, and the correlations between genes,
        from the cells of a pilot.

        Args:
            table: Raw counts of one cell type, with cells in rows and genes in columns: a pandas table,
                a numpy array or a scipy sparse matrix.
            donor: Donor of each cell, one label per cell.
            groups: One label per cell, such as "patient" or "control". If every donor has cells in both
                of two groups, the layer is for `plan_comparison(..., paired=True)`.
            depth: Total reads per cell, one number each. Required if the table contains only some of the genes.
                Defaults to the row sums.
            control: With `groups`: the label of the controls. Required by `plan_comparison`, because the
                average of the controls is the baseline.
            cells: Cells per donor in the planned study: one number, or a list of the numbers per donor.
                Defaults to those of the pilot.
            features: Gene names, for a table without column names.

        Returns:
            A layer with an individual average and variation for every gene.

        Raises:
            ValueError: If the table is not suitable for this layer. The message names the columns.

        Examples:
            >>> import numpy as np
            >>> import omnipower as op
            >>> rng = np.random.default_rng(0)
            >>> donor = np.repeat(np.arange(12), 50)                # 12 donors with 50 cells each
            >>> level = rng.gamma(5, 0.2, size=(12, 20))            # 20 genes, which differ by donor
            >>> b_cells = op.SingleCell.from_pilot(rng.poisson(level[donor]), donor, cells=200)
            >>> study = op.plan_comparison(b_cells, fold_change=2, changed_fraction=0.1)
            >>> print(f"{study.estimate_power(n=15, simulations=200).power:.0%}")
            87%
        """
        from . import pilot
        y, who, visit, person, depth, ids = pilot.read_cells(table, donor, groups, depth, features)
        sums, total, phi, share, uneven, held = pilot.sum_cells(y, who, depth)
        layer = super().from_pilot(pilot.Named(sums, ids), visit, total, control, person)
        layer.chosen = () if cells is None else ("cells",)
        cells = cls._typical(held if cells is None else cells)
        layer.cells, layer.cell_dispersion = cells, phi
        layer.mean = layer.mean * cells / held.mean()
        layer.noise = layer.noise + phi * share
        layer.extra = phi * uneven / cells
        variance = layer.pilot[0]
        layer.set_variance(variance) if person is None else layer._set_parts(variance)
        return layer

    @classmethod
    def from_reference(cls, study: str, cells: float | ArrayLike | None = None) -> Self:
        """Take the parameters of every gene from a public study, when no pilot data is available.

        Studies from different labs can differ considerably: compare several, and measure participants of your
        own if possible. Unlike `from_pilot`, this does not include correlations between features.

        Args:
            study: Name of the study and cell type, as shown by `list_references`.
            cells: Cells of this type per donor in the planned study: one number, or a list of the numbers per
                donor in a similar study. Defaults to the number in the public study.

        Returns:
            A layer with the study's average and variation for every gene, equivalent to specifying them
            directly.

        Raises:
            ValueError: If the study is not available for this layer. The message lists those that are.

        Examples:
            >>> import omnipower as op
            >>> cells = op.SingleCell.from_reference("OneK1K-NK", cells=100)
            >>> print(cells)
            SingleCell: 4,883 features, individual parameters
              source: OneK1K-NK, blood (NK cells), 78 participants (adults)
              mean: 0.05 to 246, median 0.12 per cell
              dispersion: 0.005 to 1.6, median 0.014
              cells: 100
              cell_dispersion: 0 to 101, median 0.067
            >>> study = op.plan_comparison(cells, fold_change=1.5)
            >>> print(f"{study.estimate_power(n=20, simulations=50).power:.0%}")
            71%
        """
        source, numbers = references.load(cls, study)
        layer = cls(cells=source.cells if cells is None else cells, **numbers)
        layer.source, layer.chosen = source, () if cells is None else ("cells",)
        return layer

    @classmethod
    def _fitted(cls, mean, dispersion, features):
        return cls(mean, dispersion, 1, 0, features)

    def set_variance(self, variance):
        super().set_variance(variance)
        self.log_var = self.log_var + self.extra


class Metabolomics(LogNormal):
    """A metabolomics dataset: levels of one or more metabolites, as expected in controls.

    An object represents a whole dataset, not one participant or one sample. Its parameters describe each
    metabolite across participants. A single value applies to every metabolite and is suitable only for a rough
    estimate; `from_pilot` estimates individual values.

    Levels or intensities, not logs. For log-transformed data use `Normal`.

    Args:
        cv: Coefficient of variation between participants of the same group: standard deviation / mean, before
            taking logs. 0.6 means 60%. One value for all features, or a list with one value per feature. It
            must be measured between participants, not between repeated runs of one pooled sample, which reflect
            only the precision of the instrument.
        features: Number of features, or a list of their names. Defaults to the number of values given: one,
            unless a list was given.
        missing: Proportion of values below the detection limit among controls, from 0 to 0.9. One value for all
            features, or a list with one value per feature. The built-in tests replace these values with half of
            the lowest measured value; a custom test receives NaN. For values missing at random, use `dropout`
            in the plan instead.

    Examples:
        >>> import omnipower as op
        >>> metabolites = op.Metabolomics(cv=0.6, features=300, missing=0.2)
        >>> study = op.plan_comparison(metabolites, fold_change=2)
        >>> print(f"{study.estimate_power(n=30, simulations=100).power:.0%}")
        94%
    """

    noun = "metabolite"


class Proteomics(LogNormal):
    """A proteomics dataset: levels of one or more proteins, as expected in controls.

    An object represents a whole dataset, not one participant or one sample. Its parameters describe each
    protein across participants. A single value applies to every protein and is suitable only for a rough
    estimate; `from_pilot` estimates individual values.

    Levels or intensities, not logs. For log-transformed data use `Normal`.

    Args:
        cv: Coefficient of variation between participants of the same group: standard deviation / mean, before
            taking logs. 0.6 means 60%. One value for all features, or a list with one value per feature. It
            must be measured between participants, not between repeated runs of one pooled sample, which reflect
            only the precision of the instrument.
        features: Number of features, or a list of their names. Defaults to the number of values given: one,
            unless a list was given.
        missing: Proportion of values below the detection limit among controls, from 0 to 0.9. One value for all
            features, or a list with one value per feature. The built-in tests replace these values with half of
            the lowest measured value; a custom test receives NaN. For values missing at random, use `dropout`
            in the plan instead.

    Examples:
        >>> import omnipower as op
        >>> panel = op.Proteomics(cv=[0.9, 0.7, 0.5], features=["IL6", "TNF", "CRP"])
        >>> study = op.plan_comparison(panel, fold_changes={"IL6": 2})
        >>> print(f"{study.estimate_power(n=40).power:.0%}")
        95%
    """

    noun = "protein"


class Binary(_Layer):
    """Binary data, such as the presence of a mutation or a microbe. Only for `plan_comparison`.

    Args:
        p: Proportion of controls with the characteristic, between 0 and 1: 0.2 means 20%. One value for all
            features, or a list with one value per feature.
        features: Number of features, or a list of their names. Defaults to the number of values given: one,
            unless a list was given.

    Examples:
        >>> import omnipower as op
        >>> mutation = op.Binary(p=0.2)
        >>> op.plan_comparison(mutation, odds_ratio=4).estimate_sample_size(method="formula").n
        44
    """

    effect_name = "odds_ratio"

    def __init__(self, p: float | ArrayLike, features: int | Sequence[str] | None = None) -> None:
        super().__init__(features, p=p)
        require(((self.p > 0) & (self.p < 1)).all(), "p must be between 0 and 1, e.g. 0.2 for 20%")

    @classmethod
    def from_pilot(cls, table: ArrayLike, groups: ArrayLike | None = None, control: str | None = None) -> Self:
        """Estimate the proportion of samples with each characteristic from a pilot. Features are treated as
        independent.

        Args:
            table: Values of 0 and 1, with samples in rows and features in columns: a pandas table, whose column
                names become the feature names, or a numpy array. At least 4 samples.
            groups: One label per sample, in row order, such as `["patient", "control", ...]`.
            control: With `groups`: the label of the controls. Required by `plan_comparison`, because the
                proportion among controls is the baseline.

        Returns:
            A layer with an individual `p` for every feature.

        Raises:
            ValueError: If the table is not suitable for this layer. The message names the columns.

        Examples:
            >>> import numpy as np
            >>> import omnipower as op
            >>> table = np.random.default_rng(0).binomial(1, 0.3, size=(40, 5))
            >>> mutations = op.Binary.from_pilot(table)
            >>> study = op.plan_comparison(mutations, odds_ratio=5, changed_fraction=0.2)
            >>> print(f"{study.estimate_power(n=60, simulations=200).power:.0%}")
            94%
        """
        from . import pilot
        y, ids, index = pilot.read_table(table, groups)
        base = pilot.control_rows(groups, control, len(y))
        pilot.check_columns(((y != 0) & (y != 1)).any(0), ids, "Binary requires values of 0 and 1")
        p = y[base].mean(0)
        pilot.check_columns((p == 0) | (p == 1), ids,
                            "all samples (among the controls, if given) have the same value, so p cannot be "
                            "estimated; drop the features or specify p")
        layer = cls(p, ids or y.shape[1])
        layer.baseline_known, layer.learned = control is not None or index.max() == 0, True
        return layer

    def share(self, effect):
        """Share of yes after multiplying the odds."""
        return effect * self.p / (1 - self.p + effect * self.p)

    def sample(self, z, rng=None, effect=1.0):
        return (z < ndtri(self.share(effect))).astype(float)


class Genotype(_Layer):
    """Genetic variants, coded as 0, 1 or 2 allele copies per participant. The first argument of
    `plan_correlation`.

    Participants are assumed to be unrelated and variants independent; exclude variants that are inherited
    together (in linkage disequilibrium).

    Args:
        maf: Minor allele frequency, above 0 and at most 0.5: 0.3 means 30% of all copies. One value for all
            variants, or a list with one value per variant.
        features: Number of features, or a list of their names. Defaults to the number of values given: one,
            unless a list was given.

    Examples:
        >>> import omnipower as op
        >>> variant, protein = op.Genotype(maf=0.3), op.Proteomics(cv=0.6)
        >>> op.plan_correlation(variant, protein, beta=0.4).estimate_sample_size(method="formula").n
        114
    """

    noun = "variant"
    drives = linear = True

    def __init__(self, maf: float | ArrayLike, features: int | Sequence[str] | None = None) -> None:
        super().__init__(features, maf=maf)
        require(((self.maf > 0) & (self.maf <= 0.5)).all(), "maf must be above 0 and at most 0.5")
        self.scale = np.sqrt(2 * self.maf * (1 - self.maf))

    @classmethod
    def from_pilot(cls, table: ArrayLike) -> Self:
        """Estimate allele frequencies from a pilot.

        Args:
            table: Allele counts (0, 1 or 2), with samples in rows and variants in columns: a pandas table,
                whose column names become the variant names, or a numpy array. At least 4 samples.

        Returns:
            A layer with an individual `maf` for every variant.

        Raises:
            ValueError: If the table is not suitable for this layer. The message names the columns.

        Examples:
            >>> import numpy as np
            >>> import omnipower as op
            >>> table = np.random.default_rng(0).binomial(2, 0.3, size=(50, 4))
            >>> study = op.plan_correlation(op.Genotype.from_pilot(table), op.Normal(), beta=0.8)
            >>> print(f"{study.estimate_power(n=40, simulations=200).power:.0%}")
            90%
        """
        from . import pilot
        y, ids, _ = pilot.read_table(table, None)
        pilot.check_columns(~np.isin(y, (0, 1, 2)).all(0), ids, "Genotype requires allele counts: 0, 1 or 2")
        pilot.check_columns(np.ptp(y, axis=0) == 0, ids,
                            "all samples have the same genotype; drop the variants")
        share = y.mean(0) / 2
        layer = cls(np.minimum(share, 1 - share), ids or y.shape[1])
        layer.learned = True
        return layer

    def normals(self, n, rng):
        """Not normal, but with mean 0 and SD 1, which is all that linear links need."""
        return (rng.binomial(2, self.maf, (n, self.n_features)) - 2 * self.maf) / self.scale

    def sample(self, z, rng=None):
        return np.rint(z * self.scale + 2 * self.maf)
