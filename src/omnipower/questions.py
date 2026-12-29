"""What a study wants to detect."""

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, replace
from functools import cached_property
from math import ceil, sqrt
from numbers import Integral, Real
from typing import Any

import numpy as np

from .layers import Binary, Genotype, _Layer, require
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
    beta: float | None      # or, for genotypes, one effect per copy, in SDs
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
    defaults: tuple = ()    # arguments left out, whose value a report should not call chosen
    one_sided: bool = False     # only for plan_score

    effect_label = property(lambda self: "beta" if self.genetic else "correlation")
    genetic = property(lambda self: isinstance(self.x, Genotype))
    linear = property(lambda self: self.x.linear)
    predicts = property(lambda self: self.x.noun == "score" and self.y_ids == ("trait",))     # by plan_score
    tails = property(lambda self: 1 if self.one_sided else 2)
    advice = "increase max_n if a larger study is feasible"
    exact = False

    def __str__(self):
        return (f"{self.x.n_features} x {self.y.n_features} features, {self.family_size} test(s), "
                f"{self.n_links} true link(s)")

    def __post_init__(self):
        if self.beta is not None:
            strongest = abs(self.beta) * self.x.scale.max()
            require(0 < strongest < 1, f"beta must not be 0, and {self.beta:g} would explain more "
                                       "than all of the trait's variance at this maf")
        for rho in [self.rho] if self.pairs is None else [r for *_, r in self.pairs]:
            require(rho is None or (0 < abs(rho) <= 1),
                    f"rho must be between -1 and 1 and not 0, got {rho}; omit unlinked pairs")
        self._check_observed()
        check_reliability(self.x, self.rel_x, "x")
        check_reliability(self.y, self.rel_y, "y")
        if self.pairs is not None:      # fail now, not on the first estimate
            self._fixed_truth
        elif self.has_effect:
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
        # Noise caps what can be measured; a single rho or beta may land on any pair.
        if self.beta is not None:
            most = np.sqrt(self.rel_y.min()) / self.x.scale.max()
            require(abs(self.beta) <= most * (1 + 1e-12),
                    f"an observed beta of {self.beta:g} is impossible with this reliability and maf; "
                    f"the largest possible is {most:.3f}")
        checks = ([(self.rel_x.min() * self.rel_y.min(), self.rho)] if self.rho is not None
                  else [(self.rel_x[i] * self.rel_y[j], r) for i, j, r in self.pairs or ()])
        for product, rho in checks:
            require(abs(self.to_r(rho)) <= np.sqrt(product) * (1 + 1e-12),
                    f"an observed rho of {rho} is impossible with this reliability; "
                    f"the largest possible is {self.to_rho(np.sqrt(product)):.3f}")

    def to_r(self, rho):
        """Correlation of the normals. With linear regression, links are ordinary correlations already."""
        return np.asarray(rho, float) if self.linear else latent(rho)

    def to_rho(self, r):
        return r if self.linear else rank(r)

    @cached_property
    def notes(self):
        bad = [name for name, layer, rel in (("x", self.x, self.rel_x), ("y", self.y, self.rel_y))
               if not noise_fits(layer, rel)]
        return tuple(f"the correlations in the {name} pilot are too strong for this level of assay noise, so "
                     "the strength of links between correlated neighbours is approximate; the specified "
                     "links are exact" for name in bad) + tuple(
            note for layer in (self.x, self.y) for note in layer.notes)

    @property
    def min_n(self):
        return max(20, 2 * self.x.folds) if self.x.folds else 10 if self.test is None else 3

    def at_size(self, n):
        """This study at size n, the same as it is analysed, and how many people that is worth.

        They differ for a score trained on the participants themselves: more people make a better score,
        and as every pair of people is used twice, the folds are worth half as many independent people.
        Checked by validation/cross_validation.py."""
        if not self.x.folds:
            return self, self, n
        score = self.x.trained(n)
        design = replace(self, x=score, rho=sqrt(score.r2))
        return design, design, n // 2

    def search_start(self, method):
        # Below 10, p-values of rank tests are too coarse for a search to trust.
        return max(10, self.min_n)

    @property
    def family_size(self):
        return len(self.tested_ids)

    @property
    def has_effect(self):
        return not (self.rho is None and self.beta is None and self.pairs is None)

    def largest_size(self, sign, method):
        """Largest effect size this design allows."""
        if self.genetic:
            most = np.sqrt(self.rel_y.min()) if self.effect_scale == "observed" else 0.999
            return min(0.999, float(most) - 1e-9) / self.x.scale.max()
        if self.effect_scale != "observed":
            return 0.999
        return min(0.999, float(rank(np.sqrt(self.rel_x.min() * self.rel_y.min()))) - 1e-9)

    def n_targets(self, cutoff=None):
        """How many tested true links are at least this strong."""
        if self.pairs is None:
            return self.n_links if cutoff is None or meets(self.rho, cutoff) else 0
        _, effect, chosen = self._fixed_truth
        target = chosen if cutoff is None else (effect != 0) & meets(effect, cutoff)
        return int(target.sum())

    def summary(self, n):
        """The Result fields that do not depend on the engine."""
        return dict(
            n=n, n_total=n, n_recruited=ceil(n / (1 - self.dropout) - 1e-9),
            effect=self.rho if self.beta is None else self.beta,
            effect_name="rho" if self.beta is None else "beta", effect_scale=self.effect_scale, family_size=self.family_size,
            correction=correction_name(self.correction), alpha=self.alpha)

    def describe(self):
        """The study as planned, for a record of it."""
        whole = self.family_size == self.x.n_features * self.y.n_features
        return dict(question="correlation", x=self.x.describe(), y=self.y.describe(),
                    rho=self.rho, beta=self.beta, links=None if self.pairs is None else {
                        (self.x_ids[i], self.y_ids[j]): r for i, j, r in self.pairs},
                    n_links=self.n_links, partners=self.partners, reliability=[self.rel_x, self.rel_y],
                    tested_pairs="all" if whole else self.tested_ids, dropout=self.dropout, one_sided=self.one_sided,
                    test=None if self.test is None else getattr(self.test, "__name__", "custom"))

    def sized(self, size, sign):
        return replace(self, **{"beta" if self.genetic else "rho": sign * size})

    def links(self, rng):
        """Planted links as index arrays and signed effects."""
        if self.pairs is not None:
            i, j, rho = zip(*self.pairs) if self.pairs else ((), (), ())
            return np.array(i, int), np.array(j, int), np.array(rho, float)
        # Unknown partners: redraw every time, so power averages over them.
        p, q, k = self.x.n_features, self.y.n_features, self.partners
        def with_effects(i, j):
            if self.beta is not None:
                return i, j, self.beta * self.x.scale[i]
            return i, j, np.full(self.n_links, self.rho)

        if k == 1:
            return with_effects(rng.choice(p, self.n_links, replace=False),
                                rng.choice(q, self.n_links, replace=False))
        few = np.repeat(rng.choice(min(p, q), self.n_links // k, replace=False), k)
        # Partners are shared only once every feature has been used.
        many = np.resize(rng.permutation(max(p, q)), self.n_links)
        return with_effects(few, many) if p <= q else with_effects(many, few)

    @cached_property
    def _fixed_truth(self):
        return self._truth(*self.links(None))

    def _population(self, i, j, rho):
        return Population.build(self.x, self.y, i, j, self.observed_r(i, j, rho),
                                self.rel_x, self.rel_y)

    def _truth(self, i, j, rho):
        population = self._population(i, j, rho)
        chosen, effect = np.zeros(self.family_size, bool), np.zeros(self.family_size)
        if self.x.factor is not None or self.y.factor is not None:      # links reach neighbours
            a, b = self.tested
            r = population.correlation(a, b)
            if self.effect_scale == "underlying":
                r /= np.sqrt(self.rel_x[a] * self.rel_y[b])
            effect, linked = r, np.flatnonzero(r)
            effect[linked] = self.to_rho(np.clip(r[linked], -1, 1))
        order, codes = self._tested_order
        link = i * self.y.n_features + j
        at = np.minimum(np.searchsorted(codes, link), len(codes) - 1)
        tested = codes[at] == link
        chosen[order[at[tested]]], effect[order[at[tested]]] = True, rho[tested]
        return population, effect, chosen

    @cached_property
    def whole(self):
        """Is every pair tested, x by x?"""
        order, _ = self._tested_order
        return (self.family_size == self.x.n_features * self.y.n_features
                and bool((order == np.arange(len(order))).all()))

    @cached_property
    def _tested_order(self):
        """Tested pairs as single numbers, sorted, and where each one stands."""
        codes = self.tested[0] * self.y.n_features + self.tested[1]
        order = np.argsort(codes)
        return order, codes[order]

    def truth(self, rng):
        """The population, the true correlation of every tested pair, and which the user chose."""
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
        r = self.to_r(rho)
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


def correlation_design(x, y, *, rho=None, pairs=None, beta=None, betas=None, effect_scale=None,
                       partner_fraction=None, partners=1, reliability=(1, 1), tested_pairs=None,
                       alpha=0.05, correction="bh", dropout=0.0, test=None):
    """Validate the arguments of plan_correlation."""
    require(sum(v is not None for v in (rho, pairs, beta, betas)) <= 1,
            "give rho or pairs, not both; with genotypes, only one of beta, betas, rho and pairs")
    named = "pairs" if betas is None else "betas"
    if betas is not None:
        pairs = betas
    require(pairs is None or (partner_fraction is None and partners == 1),
            "partner_fraction and partners only apply to rho and beta")
    check_layer(x)
    check_layer(y)
    require(x.between is None and y.between is None, "a pilot with person contains repeated measurements; "
                                                     "for correlations use one sample per participant, "
                                                     "without person")
    check_analysis(alpha, correction, dropout, test)
    require(not isinstance(x, Binary) and not isinstance(y, Binary),
            "Binary data is supported only in plan_comparison")

    require(not (x.compositional or y.compositional), "compositional is supported only in plan_comparison")
    genetic = isinstance(x, Genotype)
    require(not isinstance(y, Genotype), "the genotypes must come first: plan_correlation(genotypes, y)")
    require(genetic or (beta is None and betas is None), "beta and betas require a Genotype layer")
    x_ids = x.ids or tuple(f"X{i + 1}" for i in range(x.n_features))
    y_ids = y.ids or tuple(f"Y{i + 1}" for i in range(y.n_features))
    x_index, y_index = ({v: i for i, v in enumerate(ids)} for ids in (x_ids, y_ids))

    require(hasattr(reliability, "__len__") and len(reliability) == 2,
            "reliability must be a pair: (for x, for y)")
    rel_x = _reliability(reliability[0], x.n_features, "x")
    rel_y = _reliability(reliability[1], y.n_features, "y")
    require(not genetic or (rel_x == 1).all(), "reliability for genotypes must be 1")
    require(effect_scale in (None, "underlying", "observed"),
            'effect_scale must be "underlying" or "observed"')
    if x.counts or y.counts or any(np.any(getattr(v, "missing", 0)) for v in (x, y)):
        require(effect_scale != "observed", 'effect_scale="observed" is not supported for counts '
                                            'or missing values yet; use "underlying"')
        require(effect_scale, "for counts or missing values, specify the effect scale:\n"
                              '  effect_scale="underlying": the correlation of the true abundances, before it '
                              "is weakened by counting noise or values below the detection limit")
    if x.linear and y.counts and y.log_var is None:
        # beta is a slope on the log scale, which gamma abundances would not follow linearly, so
        # they are log-normal here, with the same variance.
        y = copy(y)
        y.log_var = np.log1p(y.dispersion)
    require(effect_scale or ((rel_x == 1).all() and (rel_y == 1).all()),
            'for reliability below 1, specify the effect scale:\n'
            '  effect_scale="underlying": the true correlation, before it is weakened by assay noise\n'
            '  effect_scale="observed": the measured correlation, including noise '
            "(use this for a correlation from a comparable published study)")

    if pairs is not None:
        require(isinstance(pairs, Mapping), f"{named} must be a dict of {{(x ID, y ID): size}}")
        pairs = tuple((*_locate(p, x_index, y_index), float(r)) for p, r in pairs.items())
        require(len({p[:2] for p in pairs}) == len(pairs), f"{named} lists the same link twice")
        if betas is not None:
            pairs = tuple((i, j, b * x.scale[i]) for i, j, b in pairs)
        n_links = len(pairs)
    else:
        rho = None if rho is None else float(rho)
        beta = None if beta is None else float(beta)
        smaller = min(x.n_features, y.n_features)
        fraction = 0.05 if partner_fraction is None else partner_fraction
        require(0 < fraction <= 1, "partner_fraction must be above 0 and at most 1")
        larger = max(x.n_features, y.n_features)
        require(isinstance(partners, Integral) and 1 <= partners <= larger,
                f"partners must be a whole number from 1 to {larger}, the size of the larger layer")
        n_links = partners * (1 if smaller == 1 else round(fraction * smaller))
        require(n_links, f"partner_fraction={fraction} of {smaller} features rounds to no links; "
                         "increase it, or use pairs={} for a study with no associations")

    require(tested_pairs is not None or x.n_features * y.n_features <= 20_000_000,
            "too many tests to list; plan a single pair instead, with correction=None and "
            f"alpha={alpha / x.n_features / y.n_features:.2g} (alpha divided by the number of tests)")
    if tested_pairs is None:
        tested = (np.repeat(np.arange(x.n_features), y.n_features),
                  np.tile(np.arange(y.n_features), x.n_features))
    else:
        require(pairs is not None, "tested_pairs requires pairs, which define the links")
        located = [_locate(tuple(p), x_index, y_index) for p in tested_pairs]
        require(located, "tested_pairs is empty")
        require(len(set(located)) == len(located), "tested_pairs contains duplicates")
        tested = tuple(np.array(v) for v in zip(*located))
    tested_ids = tuple((x_ids[i], y_ids[j]) for i, j in zip(*tested))

    return CorrelationDesign(x, y, x_ids, y_ids, rho, beta, pairs, n_links, int(partners), effect_scale,
                             rel_x, rel_y, tested, tested_ids, alpha, correction, dropout, test,
                             ("partner_fraction",) if partner_fraction is None and pairs is None else ())
