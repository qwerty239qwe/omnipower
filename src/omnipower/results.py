"""What an estimate returns."""

from dataclasses import dataclass, field
from math import isnan, sqrt
from typing import TYPE_CHECKING, Any

import numpy as np

from .layers import require
from .report import package_version, summarize

if TYPE_CHECKING:
    import matplotlib.axes


def _plain(value):
    """As JSON can hold it: no arrays, no nan, tuples as lists, dicts keyed by pair as lists."""
    if isinstance(value, dict):
        if any(isinstance(k, tuple) for k in value):
            return [[*map(_plain, k), _plain(v)] for k, v in value.items()]
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _plain(value.flat[0]) if value.size and (value == value.flat[0]).all() else _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and isnan(value) else value


@dataclass(frozen=True)
class CutoffResult:
    """The power for one set of targets, from `Result.at`.

    Attributes:
        power: Share of the targets that a study finds, on average, from 0 to 1.
        power_ci: 95% interval of `power`. It covers only the luck of the simulation, not whether the effect
            you chose is right. `None` from the formula.
        p_any_target: Chance that a study finds at least one target. `None` if the formula can't tell.
        n_targets: How many targets there are. An average, if it varies between simulated studies.

    Examples:
        >>> import omnipower as op
        >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
        >>> study.estimate_power(n=31, method="formula").at().n_targets
        1
    """

    power: float
    power_ci: tuple[float, float] | None
    p_any_target: float | None
    n_targets: float


@dataclass(frozen=True, repr=False)
class Result:
    """The answer to one question about a study. Print it for a summary, or take single fields.

    A field is `None` if it does not apply or could not be worked out; `unavailable` says why.

    Attributes:
        n: People with usable data: cases, for groups; pairs, if paired; the treated, with a control arm;
            people with both measurements, for links.
        n_total: The same with controls added. For pairs still the number of pairs.
        n_recruited: How many to recruit, to have enough after dropout. For groups a dict,
            `{"cases": 34, "controls": 34}`, with 0 controls if you gave `n_controls`.
        effect: The effect planned for, or the smallest one found by `estimate_detectable_effect`. `None` if
            features or pairs have their own.
        effect_scale: For links: `"underlying"` or `"observed"`, as planned.
        family_size: Number of tests that the correction covers.
        correction: The correction for testing many features.
        alpha: The error rate that the correction aims for.
        method: `"simulation"` or `"formula"`.
        simulations: Number of simulated studies. `None` from the formula.
        fdr: Share of findings that are false, on average over the simulated studies. A study that finds
            nothing counts as 0. `None` from the formula.
        fdr_ci: 95% interval of `fdr`, from the luck of the simulation only.
        fwer: Chance that a study has any false finding.
        p_any_rejection: Chance that a study finds anything, true or false.
        by_cutoff: A `CutoffResult` for every one of the `cutoffs`, or under `None` for what you planned.
        unavailable: Why fields are `None`: `{field: reason}`.
        notes: Things to know about this answer. Worth reading.
        tried: For a sample size: the results for every size tried on the way. Sizes with clearly too little
            or too much power had fewer simulations.
        crossing: For a sample size: the result that made the search stop at this `n`.
        confirmed: For a simulated sample size: did a run on fresh random numbers reach the power too?
        effect_name: What `effect` is, such as `"fold change"` or `"rho"`.
        n_controls: Number of controls. `None` for links and for pairs without a control arm.
        power_range: Lowest and highest power that a pilot leaves open, as its few people may all be more
            alike than most, or less. For groups and pairs planned from a pilot.
        n_range: The same for a sample size: `(lowest, highest)`. If the highest is `None`, not even
            `max_n` may be enough.
        paired: `True` if everyone was measured twice, or for matched pairs.
        test: Name of the test, for groups and pairs.
        seed: Start of the random numbers. Needed to repeat the answer.
        confirming: `True` if this comes from the confirmation run of a sample size, which uses random
            numbers of its own.
        replicates: What every simulated study found: `{score: one value per study}`.
        design: The checked plan behind this answer. For omnipower's own use.
        solved_for: What you asked for: `"power"`, `"n"` or `"effect"`.

    Examples:
        >>> import omnipower as op
        >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5, ratio=2)
        >>> result = study.estimate_power(n=20, method="formula")
        >>> result.n, result.n_controls, result.n_total, round(result.power, 2)
        (20, 40, 60, 0.75)
    """

    n: int
    n_total: int
    n_recruited: int | dict[str, int]
    effect: float | None
    effect_scale: str | None
    family_size: int
    correction: str
    alpha: float
    method: str
    simulations: int | None
    fdr: float | None
    fdr_ci: tuple[float, float] | None
    fwer: float | None
    p_any_rejection: float | None
    by_cutoff: dict[float | None, CutoffResult]
    unavailable: dict[str, str]
    notes: tuple[str, ...] = ()
    tried: "tuple[Result, ...]" = ()
    crossing: "Result | None" = None
    confirmed: bool | None = None
    effect_name: str = "rho"
    n_controls: int | None = None
    power_range: tuple[float, float] | None = None
    n_range: tuple[int, int | None] | None = None
    paired: bool = False
    test: str | None = None
    seed: int | None = None
    confirming: bool = False
    replicates: dict[str, np.ndarray] | None = field(default=None, compare=False)
    design: object = field(default=None, compare=False)
    solved_for: str = "power"

    def at(self, cutoff: float | None = None) -> CutoffResult:
        """The power for one of several `cutoffs`, with its interval.

        Args:
            cutoff: One of the `cutoffs` that you asked for, such as 0.3. Leave it out if there is just one,
                or none.

        Returns:
            A `CutoffResult`.

        Raises:
            ValueError: If you did not ask for this cutoff, or there are several and you give none.

        Examples:
            >>> import omnipower as op
            >>> links = {("X1", "Y1"): 0.3, ("X2", "Y2"): 0.6}
            >>> study = op.plan_correlation(op.Normal(features=5), op.Normal(features=5), pairs=links)
            >>> result = study.estimate_power(n=60, cutoffs=[0.3, 0.5], simulations=200)
            >>> result.at(0.3).power < result.at(0.5).power
            True
        """
        if cutoff is None and len(self.by_cutoff) == 1:
            return next(iter(self.by_cutoff.values()))
        if cutoff not in self.by_cutoff:
            raise ValueError(f"no such cutoff; choose with by_cutoff[...] from {list(self.by_cutoff)}")
        return self.by_cutoff[cutoff]

    @property
    def power(self) -> float:
        """Share of the real effects that a study finds, on average, from 0 to 1.

        If you asked for several `cutoffs`, use `at(cutoff).power` instead.
        """
        return self.at().power

    def summarize(self) -> str:
        """The plan in full sentences, for a grant application or a methods section.

        Below them is a table of every assumption and its source. `chosen` is what you decided; add your reason
        for it. `default` is what you left as it was, so check that it suits you. The rest names the pilot or
        public study that a number was measured in, or says `calculated`. The notes at the end are for you, not
        for your readers.

        Returns:
            The text, to `print` or to copy.

        Examples:
            >>> import omnipower as op
            >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
            >>> print(study.estimate_sample_size(method="formula").summarize())
            We need 31 cases and 31 controls with usable data. The chance (power) of
            finding a 1.5-fold difference is then 81%, using a t-test at a significance
            level of 5%. The numbers for the protein are assumed, not measured. Calculated
            by formula with omnipower 0.1.0.
            <BLANKLINE>
            Assumption              Value     Source
            Variation (cv)          0.6       chosen
            Size of the difference  1.5-fold  chosen
            Significance level      5%        default
            Dropout                 0%        default
        """
        return summarize(self)

    def to_dict(self, replicates: bool = False) -> dict[str, Any]:
        """Everything needed to report this plan or check it later, ready for `json.dump`.

        Of a pilot it holds only the average and variation of each feature, no person's values.

        Args:
            replicates: Also add what every simulated study found.

        Returns:
            The result, the plan behind it, and the versions of omnipower and numpy.

        Examples:
            >>> import omnipower as op
            >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
            >>> record = study.estimate_power(n=31, method="formula").to_dict()
            >>> record["n"], record["design"]["effect"]
            (31, 1.5)
        """
        def score(key):
            values = np.array((self.replicates or {}).get(key, ()), float)
            values = values[~np.isnan(values)]
            return float(values.std(ddof=1) / sqrt(len(values))) if len(values) > 1 else None

        out = {"omnipower": package_version(), "numpy": np.__version__, "design": self.design.describe()}
        out |= {k: getattr(self, k) for k in (
            "solved_for", "method", "simulations", "seed", "confirming", "n", "n_controls", "n_total", "n_recruited",
            "paired", "effect_name", "effect", "effect_scale", "family_size", "correction", "alpha", "test")}
        out["power"] = [{"cutoff": c, "power": v.power, "power_ci": v.power_ci,
                         "standard_error": score(f"power {c}"), "p_any_target": v.p_any_target,
                         "n_targets": v.n_targets} for c, v in self.by_cutoff.items()]
        out |= {k: getattr(self, k) for k in ("power_range", "n_range", "fdr", "fdr_ci", "fwer", "p_any_rejection")}
        out |= {"fdr_standard_error": score("fdp"), "notes": self.notes, "unavailable": self.unavailable,
                "confirmed": self.confirmed,
                "search": [{"n": r.n, "simulations": r.simulations,
                            "power": [v.power for v in r.by_cutoff.values()]} for r in self.tried]}
        if replicates:
            out["replicates"] = self.replicates
        return _plain(out)

    def __str__(self):
        groups = self.paired or self.n_controls is not None
        if self.paired and self.n_controls is None:
            lines = [f"n = {self.n} pairs"
                     + (f" (recruit {self.n_recruited})" if self.n_recruited != self.n else "")]
        elif groups:
            usable = {"cases": self.n, "controls": self.n_controls}
            lines = [f"n = {self.n} cases and {self.n_controls} controls" if not self.paired else
                     f"n = {self.n} treated and {self.n_controls} controls, each measured twice"]
            if self.n_recruited != usable:
                lines[0] += " (recruit " + " and ".join(
                    f"{k} {name}" for name, k in self.n_recruited.items() if k) + ")"
        else:
            lines = [f"n = {self.n} with both measurements"
                     + (f" (recruit {self.n_recruited})" if self.n_recruited != self.n else "")]
        if self.effect is not None:
            lines.append(f"  effect: {self.effect_name} = {self.effect:.3g}")
        for cutoff, c in self.by_cutoff.items():
            label = "power" if cutoff is None else f"power for |rho| >= {cutoff:g}"
            if isnan(c.power):
                lines.append(f"  {label}: undefined, no true association qualifies")
                continue
            ci = f" (95% CI {c.power_ci[0]:.1%} to {c.power_ci[1]:.1%})" if c.power_ci else ""
            lines.append(f"  {label}: {c.power:.1%}{ci}, {c.n_targets} "
                         + (f"changed {self.design.noun if self.design else 'feature'}(s)" if groups else "link(s)" if cutoff is None else "true association(s)"))
        if self.power_range:
            line = "  doubt from the pilot: power could be {:.0%} to {:.0%}".format(*self.power_range)
            if self.n_range:
                low, high = self.n_range
                line += f"; the n needed, {low} " + (f"to {high}" if high else "or more")
            lines.append(line)
        if self.fdr is not None:
            lines.append(f"  false discovery rate: {self.fdr:.1%}")
        noise = self.test or "assumes no assay noise"
        if self.effect_scale:
            noise = (f"beta is the change per copy in SDs of the {self.effect_scale} trait"
                     if self.effect_name == "beta" else f"rho is the {self.effect_scale} correlation")
        lines.append(f"  {self.family_size} test(s), correction: {self.correction}, "
                     f"alpha {self.alpha:g}; {noise}")
        runs = f", {self.simulations} simulated studies" if self.simulations else ""
        lines.append(f"  method: {self.method}{runs}")
        return "\n".join(lines + [f"  note: {note}" for note in self.notes])

    __repr__ = __str__


@dataclass(frozen=True)
class PowerCurve:
    """The power at several sizes, from `Study.estimate_power_curve`.

    Attributes:
        results: One `Result` per size, smallest first.

    Examples:
        >>> import omnipower as op
        >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
        >>> curve = study.estimate_power_curve([20, 30, 40], method="formula")
        >>> [result.n for result in curve.results]
        [20, 30, 40]
        >>> ax = curve.plot()
    """

    results: tuple[Result, ...]

    def first_crossing(self, power: float = 0.8, cutoff: float | None = None) -> int | None:
        """The smallest of these sizes that reaches a power.

        `Study.estimate_sample_size` also looks at the sizes in between.

        Args:
            power: Share of the real effects to find, between 0 and 1.
            cutoff: One of the `cutoffs` that you asked for, if there are several.

        Returns:
            The size, counted as `Result.n`, or `None` if none is enough.

        Examples:
            >>> import omnipower as op
            >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
            >>> study.estimate_power_curve([20, 30, 40], method="formula").first_crossing(power=0.8)
            40
        """
        require(0 < power < 1, "power must be between 0 and 1, e.g. 0.8 for 80%")
        return next((r.n for r in self.results if r.at(cutoff).power >= power), None)

    def rows(self) -> list[dict[str, Any]]:
        """The curve as a table, for `pandas.DataFrame(curve.rows())`.

        Returns:
            One dict per size and cutoff, with the keys `n`, `cutoff`, `power`, `power_low` and `power_high`
            (95% interval), `pilot_low` and `pilot_high` (what the pilot leaves open), `p_any_target`,
            `n_targets`, `fdr` and `fwer`.

        Examples:
            >>> import omnipower as op
            >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
            >>> rows = study.estimate_power_curve([20, 40], method="formula").rows()
            >>> [(row["n"], round(row["power"], 2)) for row in rows]
            [(20, 0.62), (40, 0.9)]
        """
        return [{"n": r.n, "cutoff": cutoff, "power": c.power,
                 "power_low": c.power_ci and c.power_ci[0],
                 "power_high": c.power_ci and c.power_ci[1],
                 "pilot_low": r.power_range and r.power_range[0],
                 "pilot_high": r.power_range and r.power_range[1],
                 "p_any_target": c.p_any_target, "n_targets": c.n_targets,
                 "fdr": r.fdr, "fwer": r.fwer}
                for r in self.results for cutoff, c in r.by_cutoff.items()]

    def plot(self, ax: "matplotlib.axes.Axes | None" = None, *, power: float | None = 0.8,
             label: str | None = None, **style: Any) -> "matplotlib.axes.Axes":
        """Draw the curve. This needs matplotlib.

        The small bars show the luck of the simulation: the 95% interval of the power. The shaded band, for
        plans from a pilot, shows what the few people of the pilot leave open. Several `cutoffs` get a line
        each.

        Draw several curves one after the other to compare them in one chart. In a script,
        `matplotlib.pyplot.figure()` starts a new one.

        Args:
            ax: The matplotlib chart to draw into, such as one panel of a figure. If left out, the current
                one, or a new one.
            power: Height of the dashed line, between 0 and 1. `None` for no line.
            label: Name of the curve in the legend.
            **style: Anything else goes to matplotlib's `errorbar`, such as `color="black"`, `marker="s"`,
                `linestyle=":"`, `linewidth=2` or `capsize=0`.

        Returns:
            The matplotlib chart, to change it further or save it: `ax.set_title("IL-6")`,
            `ax.set_xlim(0, 100)`, `ax.figure.savefig("power.pdf")`.

        Raises:
            ImportError: If matplotlib is not installed.

        Examples:
            >>> import omnipower as op
            >>> for fold in (1.5, 2):
            ...     study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=fold)
            ...     curve = study.estimate_power_curve([10, 20, 30, 40], method="formula")
            ...     ax = curve.plot(label=f"{fold}-fold")
            >>> ax.get_xlabel()
            'People per group'
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("plot needs matplotlib: uv add matplotlib, or pip install matplotlib") from None
        require(power is None or 0 < power < 1, "power must be between 0 and 1, e.g. 0.8 for 80%")
        ax = plt.gca() if ax is None else ax
        n = [r.n for r in self.results]
        for cutoff in self.results[0].by_cutoff:
            points = [r.by_cutoff[cutoff] for r in self.results]
            height, bars = np.array([p.power for p in points]), None
            if points[0].power_ci:
                low, high = np.transpose([p.power_ci for p in points])
                bars = np.maximum(0, [height - low, high - height])
            names = [label, None if cutoff is None else f"|rho| >= {cutoff:g}"]
            # Markers differ too: some people can't tell matplotlib's orange from its green.
            look = {"marker": "osD^vP"[len(ax.containers) % 6], "capsize": 2} | style
            line = ax.errorbar(n, height, bars, label=", ".join(filter(None, names)) or None, **look)[0]
        if all(r.power_range for r in self.results):
            name = "What the pilot leaves open"
            ax.fill_between(n, *np.transpose([r.power_range for r in self.results]), color=line.get_color(),
                            alpha=.2, linewidth=0, label=None if name in ax.get_legend_handles_labels()[1] else name)
        if power is not None:
            ax.axhline(power, color="gray", linestyle="--", linewidth=1)
        counts, before = self._counts(), ax.get_xlabel()
        if counts.lower() in before.lower():
            counts = before
        elif before:
            counts = f"{before} or {counts[0].lower()}{counts[1:]}"
        ax.set(xlabel=counts, ylabel="Power (share of real effects found)", ylim=(-.02, 1.02))
        ax.yaxis.set_major_formatter("{x:.0%}")
        if ax.get_legend_handles_labels()[1]:
            ax.legend()
        return ax

    def _counts(self):
        """What n counts, for the axis."""
        last = self.results[-1]
        if last.n_controls is None:
            return "Pairs" if last.paired else "People with both measurements"
        if all(r.n_controls == r.n for r in self.results):
            return "People per group"
        fixed = last.design.n_controls
        controls = f"{fixed} controls" if fixed else f"{last.design.ratio:g} controls each"
        return f"{'Treated people' if last.paired else 'Cases'} (plus {controls})"
