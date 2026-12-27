"""The public API: describe a study, then ask it questions."""

from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np

from .comparison import FISHER_LIMIT, ComparisonDesign, comparison_design
from .formula import formula_power
from .layers import require
from .population import Impossible
from .questions import CorrelationDesign, correlation_design
from .results import PowerCurve
from .simulation import simulate

FOR_RANGE = 200     # simulations for each end of a range, which need not be exact


def plan_correlation(x, y, **options):
    """Plan a study correlating every feature of x with every feature of y.

    x, y              layers, e.g. LogNormal(cv=0.6, features=200)
    rho               one Spearman correlation for every true link, partners unknown
    pairs             or known links, {(x ID, y ID): rho}; {} means no associations.
                      Unnamed features are called X1, X2, ... and Y1, Y2, ...
    beta              with a Genotype layer as x, instead of rho: change of y per copy, in
                      SDs of y (of its log, for LogNormal and Counts)
    betas             or named, {(variant ID, y ID): beta}
    effect_scale      "underlying" (before assay noise) or "observed" (as measured);
                      required when reliability is below 1
    partner_fraction  with rho: share of the smaller layer that has partners (0.05);
                      ignored if that layer has one feature, which always has them
    partners          with rho: how many features of the larger layer each of those is
                      linked to (1). A guess, like rho; a low guess gives a larger
                      study
    reliability       (for x, for y): share of the variance that is signal, not assay
                      noise; one number or one per feature
    tested_pairs      with pairs: the pairs to test, if not all
    alpha             error rate that the correction controls (0.05)
    correction        "bh", "by", "bonferroni", "holm", None, or a function turning
                      p-values into adjusted p-values
    dropout           share of participants without a complete pair (0)
    test              your own analysis: f(x, y, pairs) -> {pair: p-value}, where x and
                      y are dicts of feature ID to values

    With genotypes the test is linear regression on the number of copies, and rho or pairs
    mean ordinary correlations. Otherwise it is Spearman.

    Features within a layer are independent, unless the layer comes from a pilot. Power
    counts the links you specify. In a pilot layer, neighbours of the feature with several
    partners are weakly linked too (with one partner each: neighbours in the pilot layer).
    Finding those is not a false discovery, and cutoffs counts them if strong enough.
    """
    return Study(correlation_design(x, y, **options))


def plan_comparison(data, **options):
    """Plan a study comparing cases with controls, or the same people twice, feature by feature.

    data              a layer describing the controls, e.g. LogNormal(cv=0.6, features=200)

    Say how much cases differ, in the form that suits the layer:
    cohens_d          Normal: difference in means, in SDs
    fold_change       LogNormal, Counts: 1.5 is 50% higher in cases, 0.5 is halved. The
                      change in typical (median or log-scale) values, not in averages. For
                      counts, of the true abundance: low counts show a smaller change
    odds_ratio        Binary
                      One number means: this much, in features you cannot name yet.
    cohens_ds, fold_changes, odds_ratios
                      or named features, {feature ID: size}; {} means no differences.
                      Unnamed features are called F1, F2, ...

    changed_fraction  with one number: share of the features that differ (0.05); ignored
                      if there is one feature, which always differs
    gene_sets         test pathways instead, {name: list of feature IDs}. Each person gets one
                      score per set, the mean z-score of its features, and the t-test compares
                      those. Needs a pilot. The effect is that of a single feature
    changed_sets      with gene_sets: names of the sets that differ; [] means none. Without it,
                      changed_fraction of the sets are drawn at random
    changed_in_set    share of the features in a changed set that differ, all in the same
                      direction (0.5). Other sets that share them count as different too
    ratio             controls per case (1)
    n_controls        or a fixed number of controls you already have
    paired            True for before and after, tumour and normal tissue of one person, or
                      matched pairs. n then counts pairs, and "cases" are the changed half
    control_arm       with paired: True to compare the change in n treated people with that in
                      controls (ratio or n_controls), who are measured twice too. The effect
                      is the change beyond that of controls
    within_person     with paired: correlation between a person's two measurements when
                      nothing changes, on logs for LogNormal and Counts. For counts, that of
                      the true abundances: counting noise weakens what you would measure.
                      Not needed with from_pilot(..., person=...)
    alpha             error rate that the correction controls (0.05)
    correction        "bh", "by", "bonferroni", "holm", None, or a function turning
                      p-values into adjusted p-values
    dropout           share of recruited participants without usable data (0)
    test              your own analysis: f(cases, controls) -> {feature: p-value}, where
                      both are dicts of feature ID to values; with control_arm, to a table of
                      people x (before, after). With gene_sets return {set name: p-value}

    n is the number of usable cases, or pairs. cohens_d is always in SDs between people, not
    SDs of the change. The built-in test is a t-test on the values, or
    on their logs for LogNormal and Counts. If features clearly differ in spread, as in a
    pilot, it is limma's version, which shares variances between features. Binary uses
    Fisher's test. With a pilot, power averages over how well it knows each feature's spread, and
    power_range and n_range show how far off the plan could be if its people are all more alike
    than most, or less.
    """
    return Study(comparison_design(data, **options))


def _fraction(value, name, example):
    require(0 < value < 1, f"{name} must be between 0 and 1, e.g. {example}")


@dataclass(frozen=True, repr=False)
class Study:
    design: CorrelationDesign | ComparisonDesign

    def __repr__(self):
        return f"Study: {self.design}"

    def estimate_power(self, n, *, cutoffs=None, method="simulation", simulations=1000, seed=0):
        """Power with n complete pairs of measurements, or n cases.

        cutoffs: count every true link at least this strong instead, e.g. [0.3, 0.4].
        Only for plan_correlation.
        """
        self._need_effect()
        run = self._engine(self._cutoffs(cutoffs), method, simulations, seed)
        return self._allow_for_pilot(run(self.design, n))

    def estimate_power_curve(self, n, *, cutoffs=None, method="simulation", simulations=1000,
                             seed=0):
        """Power at each n in a list."""
        self._need_effect()
        require(np.ndim(n) == 1 and len(n), "n must be a list of sample sizes")
        for v in n:
            self._check_n(v)
        run = self._engine(self._cutoffs(cutoffs), method, simulations, seed)
        return PowerCurve(tuple(self._allow_for_pilot(run(self.design, v)) for v in sorted(set(n))))

    def estimate_sample_size(self, power=0.8, *, cutoff=None, max_n=10_000, method="simulation",
                             simulations=1000, seed=0):
        """Smallest n found with the target power.

        A simulated answer is re-run once on fresh random numbers, because the first
        n to cross the target tends to be a lucky one; see crossing and confirmed.
        Sizes whose power is clearly too low or high get fewer simulations; the answer never does.
        """
        self._need_effect()
        _fraction(power, "power", "0.8 for 80%")
        cutoffs = self._cutoffs(None if cutoff is None else [cutoff])
        require(self.design.n_targets(cutoffs[0]),
                "no true association or difference qualifies, so no sample size can find one")
        start = self.design.search_start(method)
        require(max_n >= start, f"max_n must be at least {start}")
        self._check_n(max_n)
        run = self._engine(cutoffs, method, simulations, seed)
        if self.design.exact and method == "formula":
            tried, first, notes = self._first_exact(start, max_n, power, run)
            return replace(self._allow_for_pilot(first), tried=tuple(tried), crossing=first,
                           notes=first.notes + notes)

        def search(design, run, lo, hi):
            """The smallest n above lo that reaches the power, or None, and all that were tried."""
            tried = []

            def reaches(n):
                tried.append(run(design, n, power))
                return tried[-1].power >= power

            while not reaches(hi):
                if hi == max_n:
                    return None, tried
                lo, hi = hi, min(2 * hi, max_n)
            while hi - lo > (1 if method == "formula" else max(1, hi // 50)):
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if reaches(mid) else (mid, hi)
            return hi, tried

        hi, tried = search(self.design, run, start - 1, start)
        require(hi, f"power is only {tried[-1].power:.0%} at n = {max_n}; {self.design.advice}")

        uneven = ("Fisher's power rises unevenly with n, so this is the smallest n found, not "
                  'surely the smallest there is; method="formula" gives exact power',
                  ) if self.design.exact else ()
        if hi == start > self.design.min_n and isinstance(self.design, ComparisonDesign):
            uneven += ("the formula cannot judge groups of fewer than 5, which might be enough; "
                       "try simulation",)

        crossing = next(r for r in tried if r.n == hi)
        tried = tuple(sorted(tried, key=lambda r: r.n))
        if method == "formula":
            return replace(self._allow_for_pilot(crossing), tried=tried, crossing=crossing,
                           notes=crossing.notes + uneven)
        result = self._allow_for_pilot(simulate(self.design, hi, cutoffs, simulations, seed, confirm=True))
        if result.power_range:
            few = self._engine(cutoffs, method, min(simulations, FOR_RANGE), seed)
            low, _ = search(self.design.at_limit(-1), few, start - 1, hi)
            high, _ = search(self.design.at_limit(1), few, hi, min(2 * hi, max_n))
            result = replace(result, n_range=(min(low or hi, hi), high))
        confirmed, notes = result.power >= power, result.notes + uneven
        if not confirmed:
            notes += (f"the search reached {crossing.power:.1%} here but a fresh confirmation run "
                      f"gave {result.power:.1%}; the true answer may be slightly larger",)
        elif result.at().power_ci[0] < power:
            notes += (f"{power:.0%} is within simulation error; more simulations would "
                      "sharpen n",)
        notes += self._partners_note(hi, simulations, seed)
        return replace(result, tried=tried, crossing=crossing, confirmed=confirmed, notes=notes)

    def estimate_detectable_effect(self, n, power=0.8, *, direction="up", method="simulation",
                                   simulations=1000, seed=0):
        """Weakest effect found with the target power; plan the study without an effect.

        direction="down" looks for negative effects, or ratios below 1.
        """
        require(not self.design.has_effect,
                "plan the study without rho, pairs or another effect to ask what it could detect")
        _fraction(power, "power", "0.8 for 80%")
        require(direction in ("up", "down"), 'direction must be "up" or "down"')
        sign = 1 if direction == "up" else -1
        run = self._engine((None,), method, simulations, seed)

        def at(size, target=power):
            return run(self.design.sized(size, sign), n, target)

        def possible(size):
            try:
                return bool(self.design.sized(size, sign))
            except Impossible:
                return False

        lo, hi = 0.0, self.design.largest_size(sign, method)
        require(hi > 0, 'the formula cannot judge smaller counts than these; use '
                        'method="simulation"')
        if not possible(hi):        # shared partners limit how strong the links can be
            while hi - lo > 0.002:
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if possible(mid) else (lo, mid)
            lo, hi = 0.0, lo
        best = at(hi)
        require(best.power >= power,
                f"power is only {best.power:.0%} even for a {self.design.effect_label} of "
                f"{best.effect:.3f}, the largest this method can try"
                + ("; simulation may go further" if method == "formula" else ""))
        while hi - lo > 0.005:
            mid = (lo + hi) / 2
            result = at(mid)
            if result.power >= power:
                hi, best = mid, result
            else:
                lo = mid
        # Only a clear-cut answer had fewer simulations, such as the largest effect possible.
        return self._allow_for_pilot(best if best.simulations in (None, simulations) else at(hi, None))

    def _allow_for_pilot(self, result):
        """Add what the power could be if the pilot's people were all more alike than most, or less."""
        design = result.design
        groups = isinstance(design, ComparisonDesign)
        why = None
        if not groups or design.data.pilot is None:
            why = "only for groups or pairs planned from a pilot of amounts or counts"
        elif design.effect_name == "cohens_d" and not design.paired and design.sets is None:
            why = "cohens_d is in SDs, so power does not depend on how large those are"
        if why:
            return replace(result, unavailable=result.unavailable | {"power_range": why})
        ends = [simulate(design.at_limit(sign), result.n, (None,), min(result.simulations, FOR_RANGE),
                         result.seed).power for sign in (1, -1)]
        return replace(result, power_range=(min(*ends, result.power), max(*ends, result.power)))

    def _first_exact(self, start, max_n, power, run):
        """Fisher's power zigzags with n, so try every n in turn. Returns results, note."""
        d = self.design
        fits = [n for n in range(start, min(max_n, FISHER_LIMIT) + 1)
                if d.controls(n) <= FISHER_LIMIT]
        require(fits, f"the exact formula stops at {FISHER_LIMIT} per group; use "
                      'method="simulation"')
        tried = []
        for n in fits:
            tried.append(run(d, n))
            if tried[-1].power >= power:
                break
        else:
            best = max(tried, key=lambda r: r.power)
            advice = d.advice if d.n_controls or fits[-1] == max_n else (
                "the exact formula goes no further; use method=\"simulation\"")
            raise ValueError(f"power is at most {best.power:.0%}, at n = {best.n}; {advice}")
        after = [run(d, m) for m in fits if n < m <= min(n * 6 // 5, n + 20)]
        dips = [str(r.n) for r in after if r.power < power]
        return tried + after, tried[-1], ((
            f"power is uneven: n = {', '.join(dips)} would fall just short of {power:.0%} again",
            ) if dips else ())

    def _partners_note(self, n, simulations, seed):
        """How much the answer leans on the assumption of one partner each."""
        d = self.design
        if isinstance(d, ComparisonDesign):
            return ()
        most = min(10, max(d.x.n_features, d.y.n_features) // max(d.n_links, 1))
        if (d.pairs is not None or d.partners > 1 or most < 2 or d.test is not None
                or d.correction not in ("bh", "by")):
            return ()
        try:
            more = replace(d, partners=most, n_links=d.n_links * most)
            power = simulate(more, n, (None,), simulations, seed).power
        except Impossible:      # links this strong leave no room for more partners
            return ()
        return (f"assumes each linked feature has one partner. With {most} each, power at this n "
                f"would be {power:.0%}, so fewer people could be enough; see partners",)

    def _need_effect(self):
        d = self.design
        how = d.effect_name if isinstance(d, ComparisonDesign) else "rho or pairs"
        require(d.has_effect, f"this study has no effect; plan it with {how}")

    def _check_n(self, n):
        low = self.design.min_n
        whole = isinstance(n, Integral) or (isinstance(n, float) and n.is_integer())
        require(whole and n >= low, f"n must be a whole number of at least {low}, got {n}")

    def _cutoffs(self, cutoffs):
        if cutoffs is None:
            return (None,)
        require(not isinstance(self.design, ComparisonDesign),
                "cutoffs are strengths of correlation; they do not apply to group comparisons")
        require(np.ndim(cutoffs) == 1 and len(cutoffs), "cutoffs must be a list, e.g. [0.3, 0.4]")
        require(self.design.beta is None, "cutoffs do not apply to one beta: the correlation it "
                                          "gives depends on the maf of each variant")
        for c in cutoffs:
            require(0 < c <= 1, "each cutoff must be above 0 and at most 1")
        return tuple(dict.fromkeys(round(float(c), 10) for c in cutoffs))

    def _engine(self, cutoffs, method, simulations, seed):
        require(method in ("simulation", "formula"), 'method must be "simulation" or "formula"')
        require(isinstance(simulations, Integral) and simulations >= 1,
                "simulations must be a whole number of at least 1")
        require(isinstance(seed, Integral) and seed >= 0, "seed must be a whole number, 0 or more")

        def run(design, n, target=None):
            self._check_n(n)
            if method == "formula":
                return formula_power(design, int(n), cutoffs)
            return simulate(design, int(n), cutoffs, simulations, seed, target=target)

        return run
