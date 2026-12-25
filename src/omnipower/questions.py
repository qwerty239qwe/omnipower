"""What a study wants to detect."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from math import ceil
from numbers import Integral, Real
from typing import Any

import numpy as np

from .layers import Binary, _Layer, require
from .population import Impossible, Population, check_reliability, noise_fits

CORRECTIONS = ("bh", "by", "bonferroni", "holm", None)


def latent(rho_s):
    """Correlation of the normals behind a population Spearman correlation."""
    rho_s = np.asarray(rho_s, float)
    return np.where(np.abs(rho_s) == 1, rho_s, 2 * np.sin(np.pi * rho_s / 6))


def rank(r):
    """Population Spearman correlation of normals with correlation r."""
    return 6 / np.pi * np.arcsin(np.asarray(r, float) / 2)


def meets(rho, cutoff):
    """Is the link at least this strong? Forgives rounding, as in 0.7 - 0.4 against 0.3."""
    return np.abs(rho) >= (cutoff or 0) - 1e-9


def valid_p(p):
    return np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()


def read_p_values(result, expected, noun):
    """Check what a user's test returned: one p-value per expected key, in that order."""
    require(isinstance(result, Mapping), f"test must return a dict of p-values keyed by {noun}")
    require(set(result) == set(expected),
            f"test must return a p-value for exactly the {noun}s it was given")
    values = [result[key] for key in expected]
    require(not any(isinstance(v, (bool, np.bool_)) for v in values),
            "test must return p-values, not True/False")
    require(all(np.ndim(v) == 0 for v in values),
            f"test must return one number per {noun}, not a list")
    p = np.array(values, float)
    require(valid_p(p), "test returned p-values that are missing or outside [0, 1]")
    return p


def check_layer(data):
    require(isinstance(data, _Layer), "the data must be described by a layer, such as "
            f"LogNormal(cv=0.6) or LogNormal.from_pilot(table), not {type(data).__name__}")


def check_analysis(alpha, correction, dropout, test):
    require(isinstance(alpha, Real) and 0 < alpha < 1, "alpha must be between 0 and 1, e.g. 0.05 for 5%")
    require(isinstance(dropout, Real) and 0 <= dropout < 1, "dropout must be at least 0 and below 1, e.g. 0.15 for 15%")
    require(callable(correction) or correction in CORRECTIONS,
            f"correction must be a function or one of {CORRECTIONS}")
    require(test is None or callable(test), "test must be a function")


def correction_name(correction):
    return getattr(correction, "__name__", "custom") if callable(correction) else (
        correction or "none")


@dataclass(frozen=True, eq=False)
class CorrelationDesign:
    """A validated study. Build it with correlation_design."""

    x: Any
    y: Any
    x_ids: tuple
    y_ids: tuple
    rho: float | None       # one effect, partners unknown
    pairs: tuple | None     # or fixed links, as (x index, y index, rho)
    n_links: int
    partners: int           # with rho: links per chosen feature of the smaller layer
    effect_scale: str | None
    rel_x: np.ndarray
    rel_y: np.ndarray
    tested: tuple           # x indices, y indices
    tested_ids: tuple       # the same pairs, as IDs
    alpha: float
    correction: Any
    dropout: float
    test: Any

    effect_label = "correlation"
    advice = "raise max_n if a larger study is realistic"
    exact = False

    def __str__(self):
        return (f"{self.x.n_features} x {self.y.n_features} features, {self.family_size} test(s), "
                f"{self.n_links} true link(s)")

    def __post_init__(self):
        for rho in [self.rho] if self.pairs is None else [r for *_, r in self.pairs]:
            require(rho is None or (0 < abs(rho) <= 1),
                    f"rho must be between -1 and 1 and not 0, got {rho}; "
                    "leave unlinked pairs out")
        self._check_observed()
        check_reliability(self.x, self.rel_x, "x")
        check_reliability(self.y, self.rel_y, "y")
        if self.pairs is not None:      # fail now, not on the first estimate
            self._fixed_truth
        elif self.rho is not None:
            self._check_placements()

    def _check_placements(self):
        """Redrawing a few impossible placements is harmless; redrawing many is biased."""
        rng, tries = np.random.default_rng(0), 60 if self.partners > 1 else 1
        failed = 0
        for _ in range(tries):
            try:
                self._population(*self.links(rng))
            except Impossible as error:
                failed, reason = failed + 1, error
        if failed > 0.05 * tries:
            raise Impossible(f"{reason} ({failed} of {tries} random placements failed)")

    def _check_observed(self):
        if self.effect_scale != "observed":
            return
        # Noise caps what can be measured; a scalar rho may land on any pair.
        checks = ([(self.rel_x.min() * self.rel_y.min(), self.rho)] if self.rho is not None
                  else [(self.rel_x[i] * self.rel_y[j], r) for i, j, r in self.pairs or ()])
        for product, rho in checks:
            require(abs(latent(rho)) <= np.sqrt(product) * (1 + 1e-12),
                    f"an observed rho of {rho} is impossible with this reliability; "
                    f"the largest possible is {rank(np.sqrt(product)):.3f}")

    @cached_property
    def notes(self):
        bad = [name for name, layer, rel in (("x", self.x, self.rel_x), ("y", self.y, self.rel_y))
               if not noise_fits(layer, rel)]
        return tuple(f"the {name} pilot's correlations are too close to come with this much assay "
                     "noise, so the strength of neighbours' links is approximate; the links you "
                     "specify are exact" for name in bad)

    @property
    def min_n(self):
        return 10 if self.test is None else 3

    def search_start(self, method):
        # Below 10, p-values of rank tests are too coarse for a search to trust.
        return max(10, self.min_n)

    @property
    def family_size(self):
        return len(self.tested_ids)

    @property
    def has_effect(self):
        return self.rho is not None or self.pairs is not None

    def largest_size(self, sign, method):
        """Largest effect size this design allows."""
        if self.effect_scale != "observed":
            return 0.999
        return min(0.999, float(rank(np.sqrt(self.rel_x.min() * self.rel_y.min()))) - 1e-9)

    def n_targets(self, cutoff=None):
        """How many tested true links are at least this strong."""
        if self.pairs is None:
            return self.n_links if meets(self.rho, cutoff) else 0
        _, effect, chosen = self._fixed_truth
        target = chosen if cutoff is None else (effect != 0) & meets(effect, cutoff)
        return int(target[self.tested].sum())

    def summary(self, n):
        """The Result fields that do not depend on the engine."""
        return dict(
            n=n, n_total=n, n_recruited=ceil(n / (1 - self.dropout) - 1e-9),
            effect=self.rho, effect_scale=self.effect_scale, family_size=self.family_size,
            correction=correction_name(self.correction), alpha=self.alpha)

    def sized(self, size, sign):
        return replace(self, rho=sign * size)

    def links(self, rng):
        """Planted links as index arrays and signed effects."""
        if self.pairs is not None:
            i, j, rho = zip(*self.pairs) if self.pairs else ((), (), ())
            return np.array(i, int), np.array(j, int), np.array(rho, float)
        # Unknown partners: redraw every time, so power averages over them.
        p, q, k = self.x.n_features, self.y.n_features, self.partners
        rho = np.full(self.n_links, self.rho)
        if k == 1:
            return (rng.choice(p, self.n_links, replace=False),
                    rng.choice(q, self.n_links, replace=False), rho)
        few = np.repeat(rng.choice(min(p, q), self.n_links // k, replace=False), k)
        # Dealt round like cards: partners are shared only once everyone has been used.
        many = np.resize(rng.permutation(max(p, q)), self.n_links)
        return (few, many, rho) if p <= q else (many, few, rho)

    @cached_property
    def _fixed_truth(self):
        return self._truth(*self.links(None))

    def _population(self, i, j, rho):
        return Population.build(self.x, self.y, i, j, self.observed_r(i, j, rho),
                                self.rel_x, self.rel_y)

    def _truth(self, i, j, rho):
        population = self._population(i, j, rho)
        chosen = np.zeros((self.x.n_features, self.y.n_features), bool)
        chosen[i, j] = True
        if self.x.factor is None and self.y.factor is None:
            effect = np.zeros(chosen.shape)     # no neighbours to pass a link on to
        else:
            r = population.correlation()
            if self.effect_scale == "underlying":
                r /= np.sqrt(np.outer(self.rel_x, self.rel_y))
            effect = rank(np.clip(r, -1, 1))
        effect[i, j] = rho
        return population, effect, chosen

    def truth(self, rng):
        """The population, the true correlation of every pair, and which ones the user chose."""
        if self.pairs is not None:
            return self._fixed_truth
        for attempt in range(100):
            try:
                return self._truth(*self.links(rng))
            except Impossible:
                # Some placements clash with the pilot's own correlations; try another.
                if attempt == 99:
                    raise

    def observed_r(self, i, j, rho):
        """Correlation of the normals behind the noisy measurements."""
        r = latent(rho)
        if self.effect_scale == "underlying":
            r = r * np.sqrt(self.rel_x[i] * self.rel_y[j])
        return r


def _reliability(value, n, name):
    try:
        v = np.asarray(value, float)
    except (TypeError, ValueError):
        v = np.array(np.nan)
    require(v.ndim <= 1 and v.size in (1, n) and ((v > 0) & (v <= 1)).all(),
            f"reliability for {name} must be above 0 and at most 1: one number, or {n} values")
    return np.broadcast_to(v, (n,))


def _locate(pair, x_index, y_index):
    require(isinstance(pair, tuple) and len(pair) == 2, f"expected an (x ID, y ID) pair, got {pair!r}")
    a, b = map(str, pair)
    require(a in x_index, f"unknown x feature {a!r}")
    require(b in y_index, f"unknown y feature {b!r}")
    return x_index[a], y_index[b]


def correlation_design(x, y, *, rho=None, pairs=None, effect_scale=None,
                       partner_fraction=None, partners=1, reliability=(1, 1), tested_pairs=None,
                       alpha=0.05, correction="bh", dropout=0.0, test=None):
    """Validate the arguments of plan_correlation."""
    require(rho is None or pairs is None, "give rho or pairs, not both")
    require(pairs is None or (partner_fraction is None and partners == 1),
            "partner_fraction and partners only apply to rho")
    check_layer(x)
    check_layer(y)
    require(x.between is None and y.between is None, "a pilot with person describes repeated "
            "measurements; for correlations use one sample per person, without person")
    check_analysis(alpha, correction, dropout, test)
    require(not isinstance(x, Binary) and not isinstance(y, Binary),
            "Binary data works only in plan_comparison for now")

    x_ids = x.ids or tuple(f"X{i + 1}" for i in range(x.n_features))
    y_ids = y.ids or tuple(f"Y{i + 1}" for i in range(y.n_features))
    x_index, y_index = ({v: i for i, v in enumerate(ids)} for ids in (x_ids, y_ids))

    require(hasattr(reliability, "__len__") and len(reliability) == 2,
            "reliability must be a pair: (for x, for y)")
    rel_x = _reliability(reliability[0], x.n_features, "x")
    rel_y = _reliability(reliability[1], y.n_features, "y")
    require(effect_scale in (None, "underlying", "observed"),
            'effect_scale must be "underlying" or "observed"')
    if x.counts or y.counts:
        require(effect_scale != "observed", 'effect_scale="observed" is not supported for counts '
                                            'yet; use "underlying"')
        require(effect_scale, "with counts, say what rho means:\n"
                '  effect_scale="underlying": the correlation of the true abundances, before '
                "counting noise weakens it")
    require(effect_scale or ((rel_x == 1).all() and (rel_y == 1).all()),
            "with reliability below 1, say what rho means:\n"
            '  effect_scale="underlying": the real correlation, before assay noise weakens it\n'
            '  effect_scale="observed": the correlation as measured, noise included '
            "(use this for a correlation from a comparable published study)")

    if pairs is not None:
        require(isinstance(pairs, Mapping), "pairs must be a dict of {(x ID, y ID): rho}")
        pairs = tuple((*_locate(p, x_index, y_index), float(r)) for p, r in pairs.items())
        require(len({p[:2] for p in pairs}) == len(pairs), "pairs lists the same link twice")
        n_links = len(pairs)
    else:
        rho = None if rho is None else float(rho)
        smaller = min(x.n_features, y.n_features)
        fraction = 0.05 if partner_fraction is None else partner_fraction
        require(0 < fraction <= 1, "partner_fraction must be above 0 and at most 1")
        larger = max(x.n_features, y.n_features)
        require(isinstance(partners, Integral) and 1 <= partners <= larger,
                f"partners must be a whole number from 1 to {larger}, the size of the larger layer")
        n_links = partners * (1 if smaller == 1 else round(fraction * smaller))
        require(n_links, f"partner_fraction={fraction} of {smaller} features rounds to no links; "
                         "increase it, or use pairs={} for a study with no associations")

    if tested_pairs is None:
        tested = (np.repeat(np.arange(x.n_features), y.n_features),
                  np.tile(np.arange(y.n_features), x.n_features))
    else:
        require(pairs is not None, "tested_pairs needs pairs, so it is clear which links are tested")
        located = [_locate(tuple(p), x_index, y_index) for p in tested_pairs]
        require(located, "tested_pairs is empty")
        require(len(set(located)) == len(located), "tested_pairs contains duplicates")
        tested = tuple(np.array(v) for v in zip(*located))
    tested_ids = tuple((x_ids[i], y_ids[j]) for i, j in zip(*tested))

    return CorrelationDesign(x, y, x_ids, y_ids, rho, pairs, n_links, int(partners), effect_scale,
                             rel_x, rel_y, tested, tested_ids, alpha, correction, dropout, test)
