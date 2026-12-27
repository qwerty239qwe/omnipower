"""A study of cases against controls, or of the same people twice."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import count
from math import ceil, exp, isfinite
from numbers import Integral, Real
from typing import Any

import numpy as np

from .group_tests import fisher, paired_t_test, t_test
from .layers import Binary, Genotype, require
from .questions import check_analysis, check_layer, correction_name, read_p_values

FISHER_LIMIT = 600      # per group, for exact power
PLURAL = {"cohens_d": "cohens_ds", "fold_change": "fold_changes", "odds_ratio": "odds_ratios"}


@dataclass(frozen=True, eq=False)
class ComparisonDesign:
    """A validated study. Build it with comparison_design."""

    data: Any
    ids: tuple
    effect: float | None    # one size, for features drawn at random
    named: dict | None      # or {feature index: size}
    n_changed: int
    ratio: float
    n_controls: int | None
    alpha: float
    correction: Any
    dropout: float
    test: Any
    paired: bool
    control_arm: bool                   # paired: compare changes with those of untreated people
    given_within: np.ndarray | None     # paired, and not from a pilot of pairs

    within = property(lambda self: self._within(self.data))
    max_size = property(lambda self: 5.0 if self.effect_name == "cohens_d" else float(np.log(100)))
    effect_name = property(lambda self: self.data.effect_name)
    effect_label = property(lambda self: self.effect_name.replace("_", " "))
    family_size = property(lambda self: len(self.ids))
    has_effect = property(lambda self: self.effect is not None or self.named is not None)
    exact = property(lambda self: isinstance(self.data, Binary) and self.test is None)

    def __str__(self):
        kind = "changes in two arms" if self.control_arm else "pairs" if self.paired else "cases against controls"
        return f"{kind}, {self.family_size} feature(s), {self.n_changed} changed"

    def _within(self, data):
        """Correlation between a person's two values. Given ones are about people: what the cells
        sampled at each visit add is new every time."""
        return data.within if self.given_within is None else self.given_within * data.steady

    def controls(self, n):
        if self.paired and not self.control_arm:
            return n
        return self.n_controls or round(self.ratio * n)

    def at_limit(self, sign):
        """This study if everything varies more (1) or less (-1), see the layer's at_limit."""
        return replace(self, data=self.data.at_limit(sign))

    @property
    def min_n(self):
        return next(n for n in count(2) if self.controls(n) >= 2)

    def search_start(self, method):
        """Where a search for n begins: the smallest study this method can judge."""
        least = 5 if method == "formula" and self.data.counts else 2
        return next((n for n in range(max(self.min_n, least), 10_000)
                     if self.controls(n) >= least), self.min_n)

    @cached_property
    def moderate(self):
        """Share variances between features? Flattering if all are said to be nearly equal,
        which real features are not."""
        if self.family_size == 1 or self.exact:
            return False
        if self.data.pilot is not None:
            return True
        spread = self.data.spread * np.sqrt(1 - self.within if self.paired else 1)
        return bool(np.log(spread).std() >= 0.2)

    @property
    def notes(self):
        notes = () if self.data.note is None else (self.data.note,)
        if self.given_within is None or not self.data.counts:
            return notes
        return notes + ("within_person is the correlation of true abundances, before counting noise; "
                "measured on low counts it is weaker",)

    @property
    def test_name(self):
        if self.test is not None:
            return getattr(self.test, "__name__", "custom")
        if self.exact:
            return "Fisher's exact test"
        name = "limma's moderated t-test" if self.moderate else "t-test"
        return f"{name} on changes" if self.control_arm else (
            f"paired {name}" if self.paired else name)

    @property
    def advice(self):
        return ("raise max_n if a larger study is realistic" if self.n_controls is None else
                f"the {self.n_controls} controls are fixed, so more controls may help more "
                "than more cases")

    def describe(self):
        """The study as planned, for a record of it."""
        return dict(question="comparison", data=self.data.describe(), effect=self.effect,
                    effects=None if self.named is None else {self.ids[i]: v for i, v in self.named.items()},
                    changed_features=self.n_changed, ratio=self.ratio, n_controls=self.n_controls,
                    dropout=self.dropout, control_arm=self.control_arm, within_person=self.given_within)

    def n_targets(self, cutoff=None):
        return self.n_changed

    def summary(self, n):
        """The Result fields that do not depend on the engine."""
        m = self.controls(n)

        def recruit(k):
            return ceil(k / (1 - self.dropout) - 1e-9)
        people = (dict(n=n, n_total=n, n_recruited=recruit(n))
                  if self.paired and not self.control_arm else dict(n=n, n_controls=m, n_total=n + m, n_recruited={
                      "cases": recruit(n), "controls": 0 if self.n_controls else recruit(m)}))
        return dict(
            **people, paired=self.paired,
            effect=self.effect, effect_name=self.effect_label, effect_scale=None,
            family_size=self.family_size, correction=correction_name(self.correction),
            alpha=self.alpha, test=self.test_name)

    def sized(self, size, sign):
        """This study with an effect `size` away from none; ratios are on the log scale."""
        effect = sign * size if self.effect_name == "cohens_d" else exp(sign * size)
        return replace(self, effect=effect)

    def largest_size(self, sign, method):
        if method == "formula" and self.data.counts and sign < 0:
            # The formula needs a mean of 3 among cases too.
            return min(self.max_size, float(np.log(max(1, self.data.mean.min() / 3))))
        return self.max_size

    def draw(self, n, data_rng, effect_rng, count_rng):
        """One simulated study: cases, controls, and per feature: is it null, its effect,
        and does the user want it found."""
        effect = np.full(self.family_size, self.data.no_effect)
        if self.named is not None:
            effect[list(self.named)] = list(self.named.values())
        else:       # which features change is unknown, so power averages over them
            effect[effect_rng.choice(len(effect), self.n_changed, replace=False)] = self.effect
        changed = effect != self.data.no_effect
        data = self.data.redrawn(effect_rng)
        if self.paired:
            within = self._within(data)
            after, before = data.draw_pairs(n, data_rng, count_rng, effect, within)
            if self.control_arm:
                later, sooner = data.draw_pairs(self.controls(n), data_rng, count_rng,
                                                data.no_effect, within)
                after, before = np.stack([before, after]), np.stack([sooner, later])
            return after, before, ~changed, effect, changed
        cases = data.draw(n, data_rng, count_rng, effect)
        controls = data.draw(self.controls(n), data_rng, count_rng, self.data.no_effect)
        return cases, controls, ~changed, effect, changed

    def p_values(self, cases, controls):
        """cases and controls: people x features, or with a control arm visits x people x
        features, the earlier visit first."""
        if self.test is not None:
            return read_p_values(self.test(dict(zip(self.ids, cases.T)),
                                           dict(zip(self.ids, controls.T))), self.ids, "feature")
        if self.exact:
            return fisher(cases, controls)
        cases, controls = map(self.data.for_test, self.data.fill(cases, controls))
        if self.control_arm:
            cases, controls = cases[1] - cases[0], controls[1] - controls[0]
        test = paired_t_test if self.paired and not self.control_arm else t_test
        return test(cases, controls, self.moderate)


def _size(value, name):
    require(isinstance(value, Real) and isfinite(value), f"{name} must be a number, got {value!r}")
    if name.startswith("cohens"):
        require(value != 0, f"{name} of 0 means no difference; leave unchanged features out")
    else:
        require(value > 0, f"{name} must be above 0, e.g. 0.5 for halved in cases")
        require(value != 1, f"{name} of 1 means no difference; leave unchanged features out")
    return float(value)


def comparison_design(data, *, cohens_d=None, cohens_ds=None, fold_change=None,
                      fold_changes=None, odds_ratio=None, odds_ratios=None, changed_fraction=None,
                      ratio=None, n_controls=None, alpha=0.05, correction="bh", dropout=0.0,
                      test=None, paired=False, control_arm=False, within_person=None):
    """Validate the arguments of plan_comparison."""
    check_layer(data)
    require(not isinstance(data, Genotype), "Genotype data works only in plan_correlation")
    check_analysis(alpha, correction, dropout, test)
    given = {k: v for k, v in dict(
        cohens_d=cohens_d, cohens_ds=cohens_ds, fold_change=fold_change, fold_changes=fold_changes,
        odds_ratio=odds_ratio, odds_ratios=odds_ratios).items() if v is not None}
    require(len(given) <= 1, f"give only one of {', '.join(given)}")
    one, several = data.effect_name, PLURAL[data.effect_name]
    for name in given:
        require(name in (one, several),
                f"{type(data).__name__} data needs {one} or {several}, not {name}")
    require(data.baseline_known, "the pilot has several groups that start at different levels, so say which one is the controls: "
                                 'from_pilot(..., control="healthy")')

    ids = data.ids or tuple(f"F{i + 1}" for i in range(data.n_features))
    effect, named = given.get(one), given.get(several)
    require(not isinstance(effect, Mapping), f"for a dict of features use {several}")
    require(named is None or changed_fraction is None,
            f"changed_fraction only applies to {one}; {several} already names the features")
    if named is not None:
        require(isinstance(named, Mapping), f"{several} must be a dict of {{feature ID: size}}")
        index = {v: i for i, v in enumerate(ids)}
        for key in named:
            require(str(key) in index, f"unknown feature {key!r}")
        require(len({str(k) for k in named}) == len(named), f"{several} lists a feature twice")
        named = {index[str(k)]: _size(v, several) for k, v in named.items()}
        n_changed = len(named)
    else:
        effect = None if effect is None else _size(effect, one)
        fraction = 0.05 if changed_fraction is None else changed_fraction
        require(isinstance(fraction, Real) and 0 < fraction <= 1, "changed_fraction must be above 0 and at most 1")
        n_changed = 1 if len(ids) == 1 else round(fraction * len(ids))
        require(n_changed, f"changed_fraction={fraction} of {len(ids)} features rounds to no "
                           f"changed features; increase it, or use {several}={{}} for a study "
                           "with no differences")

    require(paired or not control_arm, "control_arm is for before and after studies: add paired=True")
    require(paired or within_person is None, "within_person is for paired=True")
    require(paired or data.between is None, "this pilot has people measured twice; use "
                                            "paired=True, or leave person out of the pilot")
    if paired:
        require(not isinstance(data, Binary), "paired studies of Binary data are not supported yet")
        require(control_arm or (ratio is None and n_controls is None),
                "ratio and n_controls do not apply to pairs without control_arm=True")
        if data.between is not None:
            require(within_person is None, "leave out within_person: the pilot supplies it")
        else:
            require(within_person is not None,
                    "for pairs, say how alike a person's two measurements are: within_person, the "
                    "correlation between them without any change (on logs for LogNormal and "
                    "Counts), or use from_pilot(..., groups=visit, person=...)")
            try:
                within_person = np.broadcast_to(np.asarray(within_person, float), (len(ids),))
            except (TypeError, ValueError):
                raise ValueError("within_person must be one number, or one per feature") from None
            require(((within_person >= 0) & (within_person < 1)).all(),
                    "within_person must be at least 0 and below 1")
    require(ratio is None or n_controls is None, "give ratio or n_controls, not both")
    require(n_controls is None or (isinstance(n_controls, Integral) and n_controls >= 2),
            "n_controls must be a whole number of at least 2")
    ratio = 1 if ratio is None else ratio
    require(isinstance(ratio, Real) and 0.01 <= ratio <= 100,
            "ratio, the controls per case, must be between 0.01 and 100")
    return ComparisonDesign(data, ids, effect, named, n_changed, float(ratio),
                            None if n_controls is None else int(n_controls), alpha, correction,
                            dropout, test, bool(paired), bool(control_arm), within_person)
