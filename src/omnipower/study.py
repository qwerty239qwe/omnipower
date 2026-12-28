"""The public API: describe a study, then ask it questions."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Integral
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from .comparison import FISHER_LIMIT, ComparisonDesign, comparison_design
from .formula import formula_power
from .layers import Binary, Counts, Genotype, LogNormal, Normal, require
from .population import Impossible
from .questions import CorrelationDesign, correlation_design
from .results import PowerCurve, Result
from .simulation import simulate

FOR_RANGE = 200     # simulations for each end of a range, which need not be exact


def plan_correlation(
        x: Normal | LogNormal | Counts | Genotype, y: Normal | LogNormal | Counts, *,
        rho: float | None = None, pairs: Mapping[tuple[str, str], float] | None = None,
        beta: float | None = None, betas: Mapping[tuple[str, str], float] | None = None,
        effect_scale: Literal["underlying", "observed"] | None = None,
        partner_fraction: float | None = None, partners: int = 1,
        reliability: tuple[ArrayLike, ArrayLike] = (1, 1),
        tested_pairs: Iterable[tuple[str, str]] | None = None, alpha: float = 0.05,
        correction: Literal["bh", "by", "bonferroni", "holm"] | Callable[[np.ndarray], ArrayLike] | None = "bh",
        dropout: float = 0.0,
        test: Callable[[dict, dict, tuple], Mapping[tuple[str, str], float]] | None = None) -> "Study":
    """Plan a study that looks for links between two sets of measurements in the same people.

    Every feature of `x` is tested against every feature of `y`. Say how strong the real links are in one
    of four ways: `rho` or `beta` if you can't name them, `pairs` or `betas` if you can.

    The built-in test is Spearman's correlation, or linear regression on the number of copies if `x` is a
    `Genotype`. In a plan, `n` counts people with both measurements.

    Args:
        x: What the first measurements look like: a layer such as `Microbiome(...)`, or one from a pilot,
            `Microbiome.from_pilot(table)`. Any but `Binary`. Genetic variants go here.
        y: The same for the second measurements. Any but `Binary` and `Genotype`.
        rho: Strength of every real link, if you can't name them: a Spearman correlation between -1 and 1,
            not 0. An ordinary (Pearson) correlation if `x` is a `Genotype`. Which features are linked
            is drawn anew for every simulated study; `partner_fraction` and `partners` say how many.
        pairs: The real links by name, with their strength: `{("IL6", "lactate"): 0.5}`. All other pairs
            are unlinked. `{}` plans a study without any link. Features without names are called X1, X2
            and so on in `x`, and Y1, Y2 and so on in `y`.
        beta: Instead of `rho` if `x` is a `Genotype`: how much one copy of the allele changes `y`, in SDs
            of `y` (of its log, for all but `Normal`).
        betas: The same by name: `{("rs1", "IL6"): 0.4}`.
        effect_scale: Which correlation you mean if the measurements are noisy. `"underlying"` is the real
            link, part of which the noise hides. `"observed"` is what gets measured, such as in a similar
            published study. Needed if `reliability` is below 1, and for counts or data with `missing`
            values; those only work with `"underlying"`.
        partner_fraction: With `rho` or `beta`: share of the features in the smaller layer that have a
            partner in the other. 0.05 if left out. A layer with one feature always has one.
        partners: With `rho` or `beta`: how many partners each of those has. Nobody knows this beforehand;
            a low guess gives a larger, safer study.
        reliability: Share of the variation that is signal rather than lab noise, as a pair:
            `(for x, for y)`. Each is above 0 and at most 1: one number, or one per feature. Repeated
            measurements of the same samples show it.
        tested_pairs: With `pairs` or `betas`: a list of the pairs to test, if not all:
            `[("IL6", "lactate"), ("IL6", "citrate")]`. Fewer tests need a milder correction.
        alpha: Error rate that the correction aims for: 0.05 means 5%.
        correction: How to correct for testing many pairs. `"bh"` (Benjamini-Hochberg) and `"by"` limit
            the average share of findings that are false, `"bonferroni"` and `"holm"` the chance of any
            false finding. `None` corrects nothing. Or your own function, which takes an array of
            p-values and returns adjusted ones.
        dropout: Share of the people recruited who end up without usable data: 0.15 means 15%. It changes
            how many to recruit, not `n`.
        test: Your own analysis instead of the built-in test: a function `f(x, y, pairs)` that returns
            `{pair: p-value}`. `x` and `y` are dicts of feature name to an array with one value per
            person, and `pairs` lists the pairs to test. Works only by simulation.

    Returns:
        A `Study`. Ask it for a sample size, the power, a power curve or the weakest link it could find.

    Raises:
        ValueError: If something is missing, impossible or contradicts the rest. The message says what
            to change.

    Note:
        Power counts the links that you plan for. In a layer from a pilot, features that move together with
        a linked one are weakly linked too. Finding those is not counted as false.

    Examples:
        >>> import omnipower as op
        >>> microbes = op.Normal(features=100)
        >>> metabolites = op.Metabolomics(cv=0.6, features=50)
        >>> study = op.plan_correlation(microbes, metabolites, rho=0.5, partner_fraction=0.1)
        >>> print(f"{study.estimate_power(n=80, simulations=200).power:.0%}")
        73%

        One pair of measurements, which the formula answers at once:

        >>> study = op.plan_correlation(op.Normal(), op.Normal(), rho=0.4)
        >>> study.estimate_sample_size(method="formula").n
        49
    """
    # locals() holds exactly the arguments, whose checks and defaults live in correlation_design.
    return Study(correlation_design(**locals()))


def plan_comparison(
        data: Normal | LogNormal | Counts | Binary, *,
        cohens_d: float | None = None, cohens_ds: Mapping[str, float] | None = None,
        fold_change: float | None = None, fold_changes: Mapping[str, float] | None = None,
        odds_ratio: float | None = None, odds_ratios: Mapping[str, float] | None = None,
        changed_fraction: float | None = None, gene_sets: Mapping[str, Iterable[str]] | None = None,
        changed_sets: Iterable[str] | None = None, changed_in_set: float | None = None,
        ratio: float | None = None, n_controls: int | None = None, alpha: float = 0.05,
        correction: Literal["bh", "by", "bonferroni", "holm"] | Callable[[np.ndarray], ArrayLike] | None = "bh",
        dropout: float = 0.0, test: Callable[[dict, dict], Mapping[str, float]] | None = None,
        paired: bool = False, control_arm: bool = False,
        within_person: float | ArrayLike | None = None) -> "Study":
    """Plan a study that compares cases with controls, or the same people twice, feature by feature.

    Say how much the features differ, in the form that suits the data:

    - `cohens_d` for `Normal`
    - `fold_change` for counts, metabolites and proteins
    - `odds_ratio` for `Binary`

    One number means that this much changes in features you can't name yet; `changed_fraction` says how
    many. If you can name them, use `cohens_ds`, `fold_changes` or `odds_ratios` instead.

    In a plan, `n` counts people **per group**: the cases with usable data. For pairs it counts pairs.

    The built-in test is a t-test on the values, or on their logs for all but `Normal`. If features clearly
    differ in spread, as in any pilot, it is limma's version, which shares variances between features.
    `Binary` uses Fisher's exact test.

    Args:
        data: What the controls look like: a layer such as `RNASeq(...)`, or one from a pilot,
            `RNASeq.from_pilot(table)`. Any but `Genotype`.
        cohens_d: For `Normal`: how far cases are from controls on average, in SDs between people. 0.5 is
            half an SD higher, -0.5 half an SD lower.
        cohens_ds: The same for features that you name: `{"memory": 0.5}`. All others stay the same. `{}`
            plans a study where nothing differs. Features without names are called F1, F2 and so on.
        fold_change: For counts, metabolites and proteins: cases divided by controls. 1.5 is 50% higher in
            cases, 0.5 is halved. It is a ratio, not a log: from a log2 fold change use
            `2**log2_fold_change`. It is about typical (median) values, not averages, and for counts
            about the true abundance, of which low counts show only part.
        fold_changes: The same for features that you name: `{"IL6": 1.5, "TNF": 0.5}`.
        odds_ratio: For `Binary`: the odds of a yes in cases divided by those in controls. 2 doubles them.
        odds_ratios: The same for features that you name: `{"TP53": 3}`.
        changed_fraction: Share of the features that differ, above 0 and at most 1. 0.05 if left out. Which
            ones is drawn anew for every simulated study. Only with `cohens_d`, `fold_change` or
            `odds_ratio`; with `gene_sets`, the share of the sets. A single feature always differs.
        gene_sets: Test pathways instead of single features: `{"Interferon": ["IFIT1", "MX1"]}`, with the
            feature names of the pilot. Everyone gets one score per set, the average z-score of its
            genes, and the scores are compared. Needs data from a pilot. The effect stays that of a
            single gene.
        changed_sets: With `gene_sets`: names of the sets that differ. `[]` means none. If left out,
            `changed_fraction` of them, drawn anew for every simulated study.
        changed_in_set: With `gene_sets`: share of the genes in a changed set that differ, all in the same
            direction. 0.5 if left out. Other sets with those genes then differ too, so finding them is
            not counted as false.
        ratio: Controls per case: 2 means two controls for every case. 1 if left out.
        n_controls: Or a fixed number of controls that you already have. They don't count as people to
            recruit.
        alpha: Error rate that the correction aims for: 0.05 means 5%.
        correction: How to correct for testing many features. `"bh"` (Benjamini-Hochberg) and `"by"` limit
            the average share of findings that are false, `"bonferroni"` and `"holm"` the chance of any
            false finding. `None` corrects nothing. Or your own function, which takes an array of
            p-values and returns adjusted ones.
        dropout: Share of the people recruited who end up without usable data: 0.15 means 15%. It changes
            how many to recruit, not `n`.
        test: Your own analysis instead of the built-in test: a function `f(cases, controls)` that returns
            `{feature: p-value}`, or `{set: p-value}` with `gene_sets`. Both arguments are dicts of
            feature name to an array with one value per person; with `control_arm`, one row per person
            and the columns before and after. Works only by simulation.
        paired: `True` if everyone is measured twice, such as before and after or in tumour and normal
            tissue, or if cases and controls are matched one to one. The cases are then the changed
            half of each pair.
        control_arm: With `paired`: `True` if there are also untreated people measured twice. The study
            then compares the change in the `n` treated people with that in the controls, whose number
            `ratio` or `n_controls` gives. The effect is the change beyond that of the controls.
        within_person: With `paired`: how alike a person's two measurements are when nothing changes, as a
            correlation: at least 0 and below 1, one number or one per feature. On logs for all but
            `Normal`; for counts, that of the true abundances. The higher, the fewer people you need.
            Leave it out if the data is from `from_pilot(..., person=...)`, which learns it.

    Returns:
        A `Study`. Ask it for a sample size, the power, a power curve or the smallest effect it could find.

    Raises:
        ValueError: If something is missing, impossible or contradicts the rest. The message says what
            to change.

    Examples:
        One protein, 50% higher in patients:

        >>> import omnipower as op
        >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
        >>> study.estimate_sample_size(method="formula").n
        31

        1,000 genes, 5% of which double, with two controls per case:

        >>> genes = op.RNASeq(mean=50, dispersion=0.3, features=1000)
        >>> study = op.plan_comparison(genes, fold_change=2, ratio=2)
        >>> print(f"{study.estimate_power(n=20, simulations=100).power:.0%}")
        81%

        Before and after treatment:

        >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5, paired=True,
        ...                            within_person=0.5)
        >>> study.estimate_sample_size(method="formula").n
        17
    """
    # locals() holds exactly the arguments, whose checks and defaults live in comparison_design.
    return Study(comparison_design(**locals()))


def _fraction(value, name, example):
    require(0 < value < 1, f"{name} must be between 0 and 1, e.g. {example}")


@dataclass(frozen=True, repr=False)
class Study:
    """A planned study, from `plan_comparison`, `plan_correlation` or `plan_score`. Ask it questions.

    The first three questions need a plan with an effect, `estimate_detectable_effect` one without.

    Examples:
        >>> import omnipower as op
        >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
        >>> study
        Study: cases against controls, 1 feature(s), 1 changed
        >>> print(study.estimate_sample_size(method="formula"))
        n = 31 cases and 31 controls
          effect: fold change = 1.5
          power: 80.9%, 1 changed feature(s)
          1 test(s), correction: bh, alpha 0.05; t-test
          method: formula
    """

    design: CorrelationDesign | ComparisonDesign

    def __repr__(self):
        return f"Study: {self.design}"

    def estimate_power(self, n: int, *, cutoffs: Sequence[float] | None = None,
                       method: Literal["simulation", "formula"] = "simulation",
                       simulations: int = 1000, seed: int = 0) -> Result:
        """How much of what is really there would a study of this size find?

        Args:
            n: People with usable data. For groups, **per group**: the number of cases. For pairs, the number
                of pairs. For links, people with both measurements: at least 10, or 3 with your own test.
            cutoffs: For links: the power for all real links of at least these strengths, such as
                `[0.3, 0.5]`, instead of those that you planned for. Not with `beta`.
            method: `"simulation"` makes up many studies and counts what they find. It works for every plan.
                `"formula"` calculates the answer, usually at once, but only for simple plans, and tells
                you if it can't.
            simulations: How many studies to make up. More are slower and more exact: with 1,000, the power
                of a single test is good to about 3 points. Ignored by the formula.
            seed: Start of the random numbers: a whole number, 0 or more. The same seed gives the same
                answer; try another to see how much chance matters.

        Returns:
            A `Result`. Print it, or take `result.power`.

        Raises:
            ValueError: If the plan has no effect, or the formula can't answer.

        Examples:
            >>> import omnipower as op
            >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
            >>> round(study.estimate_power(n=20, method="formula").power, 2)
            0.62
        """
        self._need_effect()
        run = self._engine(self._cutoffs(cutoffs), method, simulations, seed)
        return self._allow_for_pilot(run(self.design, n))

    def estimate_power_curve(self, n: Sequence[int], *, cutoffs: Sequence[float] | None = None,
                             method: Literal["simulation", "formula"] = "simulation",
                             simulations: int = 1000, seed: int = 0) -> PowerCurve:
        """How does the power grow with more people?

        Args:
            n: Several sizes, such as `[10, 20, 30]` or `range(10, 60, 10)`. Counted as in `estimate_power`:
                per group, or pairs.
            cutoffs: For links: the power for all real links of at least these strengths, such as
                `[0.3, 0.5]`, instead of those that you planned for. Not with `beta`.
            method: `"simulation"` makes up many studies and counts what they find. It works for every plan.
                `"formula"` calculates the answer, usually at once, but only for simple plans, and tells
                you if it can't.
            simulations: How many studies to make up. More are slower and more exact: with 1,000, the power
                of a single test is good to about 3 points. Ignored by the formula.
            seed: Start of the random numbers: a whole number, 0 or more. The same seed gives the same
                answer; try another to see how much chance matters.

        Returns:
            A `PowerCurve`, with one `Result` per size. Draw it with `plot()`.

        Raises:
            ValueError: If the plan has no effect, or the formula can't answer.

        Examples:
            >>> import omnipower as op
            >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
            >>> curve = study.estimate_power_curve([10, 20, 40], method="formula")
            >>> [round(result.power, 2) for result in curve.results]
            [0.34, 0.62, 0.9]
        """
        self._need_effect()
        require(np.ndim(n) == 1 and len(n), "n must be a list of sample sizes")
        for v in n:
            self._check_n(v)
        run = self._engine(self._cutoffs(cutoffs), method, simulations, seed)
        return PowerCurve(tuple(self._allow_for_pilot(run(self.design, v)) for v in sorted(set(n))))

    def estimate_sample_size(self, power: float = 0.8, *, cutoff: float | None = None, max_n: int = 10_000,
                             method: Literal["simulation", "formula"] = "simulation",
                             simulations: int = 1000, seed: int = 0) -> Result:
        """How many people does the study need?

        A simulated answer is run once more on fresh random numbers, because the first size to reach the
        target tends to be a lucky one. If that run falls short, `notes` says so.

        Args:
            power: Share of the real effects that the study should find on average, between 0 and 1.
            cutoff: For links: count all real links of at least this strength, such as 0.3, instead of
                those that you planned for. Not with `beta`.
            max_n: The largest size to consider. If not even that is enough, you get an error.
            method: `"simulation"` makes up many studies and counts what they find. It works for every plan.
                `"formula"` calculates the answer, usually at once, but only for simple plans, and tells
                you if it can't.
            simulations: How many studies to make up. More are slower and more exact: with 1,000, the power
                of a single test is good to about 3 points. Ignored by the formula.
            seed: Start of the random numbers: a whole number, 0 or more. The same seed gives the same
                answer; try another to see how much chance matters.

        Returns:
            A `Result` for the smallest size found. `result.n` counts people **per group**, or pairs, and
            `result.n_recruited` allows for dropout. `result.summarize()` writes it out for an application.

        Raises:
            ValueError: If the plan has no effect, `max_n` is not enough, or the formula can't answer.

        Examples:
            >>> import omnipower as op
            >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5, dropout=0.1)
            >>> result = study.estimate_sample_size(power=0.9, method="formula")
            >>> result.n, result.n_total, result.n_recruited
            (41, 82, {'cases': 46, 'controls': 46})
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
            return replace(self._allow_for_pilot(first), solved_for="n", tried=tuple(tried), crossing=first,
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
            return replace(self._allow_for_pilot(crossing), solved_for="n", tried=tried, crossing=crossing,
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
        return replace(result, solved_for="n", tried=tried, crossing=crossing, confirmed=confirmed, notes=notes)

    def estimate_detectable_effect(self, n: int, power: float = 0.8, *,
                                   direction: Literal["up", "down"] = "up",
                                   method: Literal["simulation", "formula"] = "simulation",
                                   simulations: int = 1000, seed: int = 0) -> Result:
        """What is the smallest effect that a study of this size could find?

        Plan the study without an effect: leave out `fold_change`, `rho` and the like.

        Args:
            n: People with usable data. For groups, **per group**: the number of cases. For pairs, the number
                of pairs. For links, people with both measurements: at least 10, or 3 with your own test.
            power: Share of the real effects that the study should find on average, between 0 and 1.
            direction: `"up"` looks for increases and positive links, `"down"` for decreases and negative
                ones.
            method: `"simulation"` makes up many studies and counts what they find. It works for every plan.
                `"formula"` calculates the answer, usually at once, but only for simple plans, and tells
                you if it can't.
            simulations: How many studies to make up. More are slower and more exact: with 1,000, the power
                of a single test is good to about 3 points. Ignored by the formula.
            seed: Start of the random numbers: a whole number, 0 or more. The same seed gives the same
                answer; try another to see how much chance matters.

        Returns:
            A `Result`. `result.effect` is the smallest effect found, and `result.effect_name` says what it
            is.

        Raises:
            ValueError: If the plan has an effect already, not even the largest possible effect is found, or
                the formula can't answer.

        Examples:
            >>> import omnipower as op
            >>> study = op.plan_comparison(op.Proteomics(cv=0.6))
            >>> result = study.estimate_detectable_effect(n=20, method="formula")
            >>> result.effect_name, round(result.effect, 2)
            ('fold change', 1.66)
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
        best = best if best.simulations in (None, simulations) else at(hi, None)
        return replace(self._allow_for_pilot(best), solved_for="effect")

    def _allow_for_pilot(self, result):
        """Add what the power could be if the pilot's people were all more alike than most, or less."""
        design = result.design
        groups = isinstance(design, ComparisonDesign)
        why = None
        if not groups or design.data.pilot is None:
            why = "only for groups or pairs planned from a pilot of amounts or counts"
        elif not design.n_changed:
            why = "nothing differs in this study, so there is no power"
        elif design.effect_name == "cohens_d" and design.sets is None and design.data.between is None:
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
