"""A study of cases against controls, or of the same people twice."""

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import count
from math import ceil, exp, isfinite
from numbers import Integral, Real
from typing import Any

import numpy as np

from .gene_sets import GeneSets, read_gene_sets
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
    sets: GeneSets | None = None        # test these, not single features
    defaults: tuple = ()                # arguments left out, whose value a report should not call chosen
    one_sided: bool = False             # only for plan_score

    within = property(lambda self: self._within(self.data))
    max_size = property(lambda self: 5.0 if self.effect_name == "cohens_d" else float(np.log(100)))
    effect_name = property(lambda self: self.data.effect_name)
    effect_label = property(lambda self: self.effect_name.replace("_", " "))
    tested_ids = property(lambda self: self.ids if self.sets is None else self.sets.names)
    noun = property(lambda self: "feature" if self.sets is None else "gene set")
    family_size = property(lambda self: len(self.tested_ids))
    has_effect = property(lambda self: self.effect is not None or self.named is not None)
    exact = property(lambda self: isinstance(self.data, Binary) and self.test is None)
    predicts = property(lambda self: self.data.noun == "score")
    tails = property(lambda self: 1 if self.one_sided else 2)

    def __str__(self):
        kind = "changes in two arms" if self.control_arm else "pairs" if self.paired else "cases against controls"
        return f"{kind}, {self.family_size} {self.noun}(s), {self.n_changed} changed"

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
        sets = None if self.sets is None else replace(self.sets, settled=True)
        if sets and self.effect_name == "cohens_d":
            # In SDs of a gene, so its spread changes nothing; that of a set's score, or of its
            # change in pairs, does.
            return replace(self, sets=sets, effect=self.effect / np.sqrt(self.data.limit(sign)))
        return replace(self, sets=sets, data=self.data.at_limit(sign))

    @property
    def min_n(self):
        least = max(4, self.data.folds) if self.data.folds else 2
        return next(n for n in count(least) if self.controls(n) >= least)

    def at_size(self, n):
        """See CorrelationDesign.at_size."""
        if not self.data.folds:
            return self, self, n
        controls = self.controls(n)
        score = self.data.trained((n, controls))
        design = replace(self, data=score, effect=score.cohens_d)
        return design, replace(design, n_controls=controls // 2), n // 2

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
        notes = self.data.notes
        if self.sets is not None:
            notes += self.sets.notes
        if (self.effect is not None and self.effect_name == "fold_change" and self.family_size > 1
                and self.data.pilot is None and np.ptp(self.data.spread) == 0):
            # Measured by validation/one_value.py.
            notes += ("all features have identical variation, which underestimates the sample size: in six "
                      "real datasets, 1.1 to 2 times as many participants were needed. See from_pilot",)
        if self.given_within is None or not self.data.counts:
            return notes
        return notes + ("within_person is the correlation of the true abundances, before counting noise; the "
                        "correlation of low measured counts is weaker",)

    @property
    def test_name(self):
        if self.test is not None:
            return getattr(self.test, "__name__", "custom")
        if self.exact:
            return "Fisher's exact test"
        name = "limma's moderated t-test" if self.moderate else "t-test"
        if self.sets is not None:
            name += " on gene set scores"
        return f"{name} on changes" if self.control_arm else (
            f"paired {name}" if self.paired else name)

    @property
    def advice(self):
        return ("increase max_n if a larger study is feasible" if self.n_controls is None else
                f"the number of controls is fixed at {self.n_controls}; additional controls may increase the "
                "power more than additional cases")

    def describe(self):
        """The study as planned, for a record of it."""
        return dict(question="comparison", data=self.data.describe(), effect=self.effect,
                    effects=None if self.named is None else {self.ids[i]: v for i, v in self.named.items()},
                    changed_features=self.n_changed, ratio=self.ratio, n_controls=self.n_controls,
                    dropout=self.dropout, control_arm=self.control_arm, within_person=self.given_within,
                    one_sided=self.one_sided) | (
            {} if self.sets is None else dict(
                gene_sets=self.sets.members(self.ids), changed_in_set=self.sets.part,
                changed_sets=None if self.sets.changed is None else [self.sets.names[i] for i in self.sets.changed]))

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
        """One simulated study: cases, controls, and per feature or gene set: is it null, its effect,
        and does the user want it found."""
        effect = np.full(self.data.n_features, self.data.no_effect)
        if self.sets is not None:
            sets, features = self.sets.pick(self.n_changed, effect_rng)
            if len(features):
                effect[features] = self.effect
        elif self.named is not None:
            effect[list(self.named)] = list(self.named.values())
        else:       # which features change is unknown, so power averages over them
            effect[effect_rng.choice(len(effect), self.n_changed, replace=False)] = self.effect
        changed = effect != self.data.no_effect
        truth = (~changed, effect, changed) if self.sets is None else self.sets.truth(sets, changed)
        data = self.data.redrawn(effect_rng) if self.sets is None else self.data.redrawn_together(
            None if self.sets.settled else effect_rng)
        if self.paired:
            within = self._within(data)
            after, before = data.draw_pairs(n, data_rng, count_rng, effect, within)
            if self.control_arm:
                later, sooner = data.draw_pairs(self.controls(n), data_rng, count_rng,
                                                data.no_effect, within)
                after, before = np.stack([before, after]), np.stack([sooner, later])
            return after, before, *truth
        cases = data.draw(n, data_rng, count_rng, effect)
        controls = data.draw(self.controls(n), data_rng, count_rng, self.data.no_effect)
        return cases, controls, *truth

    def p_values(self, cases, controls):
        """cases and controls: people x features, or with a control arm visits x people x
        features, the earlier visit first."""
        if self.test is not None:
            return read_p_values(self.test(dict(zip(self.ids, cases.T)),
                                           dict(zip(self.ids, controls.T))), self.tested_ids, self.noun)
        if self.exact:
            return fisher(cases, controls)
        cases, controls = map(self.data.for_test, self.data.fill(cases, controls))
        if self.sets is not None:
            cases, controls = self.sets.scores(cases, controls)
        if self.control_arm:
            cases, controls = cases[1] - cases[0], controls[1] - controls[0]
        test = paired_t_test if self.paired and not self.control_arm else t_test
        p = test(cases, controls, self.moderate)
        if self.one_sided:
            expected = (cases.mean(0) > controls.mean(0)) == (self.effect > 0)
            p = np.where(expected, p / 2, 1 - p / 2)
        return p


def _size(value, name):
    require(isinstance(value, Real) and isfinite(value), f"{name} must be a number, got {value!r}")
    if name.startswith("cohens"):
        require(value != 0, f"{name} of 0 means no difference; omit unchanged features")
    else:
        require(value > 0, f"{name} must be above 0, e.g. 0.5 for halved in cases")
        require(value != 1, f"{name} of 1 means no difference; omit unchanged features")
    return float(value)


def comparison_design(data, *, cohens_d=None, cohens_ds=None, fold_change=None,
                      fold_changes=None, odds_ratio=None, odds_ratios=None, changed_fraction=None,
                      gene_sets=None, changed_sets=None, changed_in_set=None, ratio=None, n_controls=None, alpha=0.05, correction="bh", dropout=0.0,
                      test=None, paired=False, control_arm=False, within_person=None):
    """Validate the arguments of plan_comparison."""
    check_layer(data)
    require(not isinstance(data, Genotype), "Genotype data is supported only in plan_correlation")
    check_analysis(alpha, correction, dropout, test)
    given = {k: v for k, v in dict(
        cohens_d=cohens_d, cohens_ds=cohens_ds, fold_change=fold_change, fold_changes=fold_changes,
        odds_ratio=odds_ratio, odds_ratios=odds_ratios).items() if v is not None}
    require(len(given) <= 1, f"give only one of {', '.join(given)}")
    one, several = data.effect_name, PLURAL[data.effect_name]
    for name in given:
        require(name in (one, several),
                f"{type(data).__name__} data needs {one} or {several}, not {name}")
    require(data.baseline_known, "the pilot has several groups with different baseline levels; specify the "
                                 'control group: from_pilot(..., control="healthy")')

    ids = data.ids or tuple(f"F{i + 1}" for i in range(data.n_features))
    effect, named, sets = given.get(one), given.get(several), None
    if gene_sets is None:
        require(changed_sets is None and changed_in_set is None,
                "changed_sets and changed_in_set require gene_sets")
    else:
        require(not isinstance(data, Binary), "gene_sets does not support Binary data")
        require(named is None, f"with gene_sets, use {one} and specify the changed sets with changed_sets")
        require(data.factor is not None, "gene_sets requires pilot data, e.g. RNASeq.from_pilot(...): genes "
                                         "of a set are correlated, and without these correlations the power "
                                         "is far too high")
        require(changed_sets is None or changed_fraction is None, "give changed_sets or changed_fraction, not both")
        sets = read_gene_sets(gene_sets, changed_sets, changed_in_set, ids)
        data = copy(data)
        data.doubt = sets.doubt(data)
    tested = ids if sets is None else sets.names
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
    elif sets is not None and sets.changed is not None:
        n_changed = len(sets.changed)
        if n_changed:
            effect = None if effect is None else _size(effect, one)
        else:
            effect, named = None, {}        # a study with no differences
    else:
        effect = None if effect is None else _size(effect, one)
        fraction = 0.05 if changed_fraction is None else changed_fraction
        require(isinstance(fraction, Real) and 0 < fraction <= 1, "changed_fraction must be above 0 and at most 1")
        n_changed = 1 if len(tested) == 1 else round(fraction * len(tested))
        what, none = ("features", f"{several}={{}}") if sets is None else ("gene sets", "changed_sets=[]")
        require(n_changed, f"changed_fraction={fraction} of {len(tested)} {what} rounds to no changed {what}; "
                           f"increase it, or use {none} for a study with no differences")

    require(paired or not control_arm, "control_arm requires paired=True")
    require(paired or within_person is None, "within_person requires paired=True")
    require(paired or data.between is None, "this pilot has repeated measurements; use paired=True, or omit "
                                            "person in from_pilot")
    if paired:
        require(not isinstance(data, Binary), "paired studies of Binary data are not supported yet")
        require(control_arm or (ratio is None and n_controls is None),
                "ratio and n_controls do not apply to pairs without control_arm=True")
        if data.between is not None:
            require(within_person is None, "omit within_person: it is estimated from the pilot")
        else:
            require(within_person is not None,
                    "paired studies require within_person, the correlation between a person's two "
                    "measurements in the absence of change (on logs for LogNormal and Counts), or "
                    "from_pilot(..., groups=visit, person=...)")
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
                            dropout, test, bool(paired), bool(control_arm), within_person, sets, tuple(
                                k for k, given in (("changed_fraction", (changed_fraction, named, changed_sets)),
                                                   ("changed_in_set", (changed_in_set,)))
                                if all(v is None for v in given)))
