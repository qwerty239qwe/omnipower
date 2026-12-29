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
        power: Average proportion of the targets that a study detects, from 0 to 1.
        power_ci: 95% confidence interval of `power`. It covers only the simulation error, not the uncertainty
            of the assumed effect. `None` for the formula.
        p_any_target: Probability that a study detects at least one target. `None` if not available from the
            formula.
        n_targets: Number of targets, or their average if it varies between simulated studies.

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
    """The result of an estimate. Print it for an overview, or access individual fields.

    A field is `None` if it does not apply or is not available; `unavailable` states the reason.

    Attributes:
        n: Number of participants with usable data: cases for groups, pairs for paired studies, treated
            participants with a control arm, and participants with both measurements for links.
        n_total: The same including controls. For pairs, the number of pairs.
        n_recruited: Number to recruit, allowing for dropout. For groups a dict, `{"cases": 34, "controls":
            34}`, with 0 controls if `n_controls` was given.
        effect: The planned effect, or the smallest one found by `estimate_detectable_effect`. `None` if
            features or pairs have individual effects.
        effect_scale: For links: `"underlying"` or `"observed"`, as planned.
        family_size: Number of tests covered by the correction.
        correction: Correction for multiple testing.
        alpha: Target error rate of the correction.
        method: `"simulation"` or `"formula"`.
        simulations: Number of simulated studies. `None` for the formula.
        fdr: False discovery rate: the average proportion of findings that are false. A simulated study without
            findings counts as 0. `None` for the formula.
        fdr_ci: 95% confidence interval of `fdr`. It covers only the simulation error.
        fwer: Family-wise error rate: the probability that a study has any false finding.
        p_any_rejection: Probability that a study has any finding, true or false.
        by_cutoff: A `CutoffResult` for each of the `cutoffs`, or under `None` for the planned effects.
        unavailable: Reasons why fields are `None`: `{field: reason}`.
        notes: Warnings and remarks that affect the interpretation of the result.
        tried: For a sample size: the results of all sizes evaluated in the search. Sizes with clearly
            insufficient or excessive power were simulated fewer times.
        crossing: For a sample size: the result at which the search stopped.
        confirmed: For a simulated sample size: whether the independent confirmation run also reached the target
            power.
        effect_name: Type of `effect`, such as `"fold change"` or `"rho"`.
        n_controls: Number of controls. `None` for links and for pairs without a control arm.
        power_range: Lowest and highest power compatible with the pilot, whose few participants may vary more or
            less than the population. For groups and pairs planned from a pilot.
        n_range: The same for the sample size: `(lowest, highest)`. The highest is `None` if even `max_n` may
            not be sufficient.
        paired: `True` if every participant was measured twice, or for matched pairs.
        test: Name of the test, for groups and pairs.
        seed: Seed of the random numbers, needed to reproduce the result.
        confirming: `True` for the confirmation run of a sample size, which uses independent random numbers.
        replicates: Outcome of every simulated study: `{score: one value per study}`.
        design: The validated plan behind this result, for internal use.
        solved_for: The estimated quantity: `"power"`, `"n"` or `"effect"`.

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
        """Return the power for one of several `cutoffs`, with its confidence interval.

        Args:
            cutoff: One of the requested `cutoffs`, such as 0.3. Not needed if there is only one, or none.

        Returns:
            A `CutoffResult`.

        Raises:
            ValueError: If this cutoff was not requested, or if there are several and none is specified.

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
            raise ValueError(f"specify one of the cutoffs {list(self.by_cutoff)}")
        return self.by_cutoff[cutoff]

    @property
    def power(self) -> float:
        """Average proportion of the true effects that a study detects, from 0 to 1.

        With several `cutoffs`, use `at(cutoff).power` instead.
        """
        return self.at().power

    def summarize(self) -> str:
        """Describe the plan in full sentences, for a grant application or a methods section.

        The text is followed by a table of all assumptions and their sources. `chosen` marks values that you
        specified; justify them in the application. `default` marks values left unchanged; check that they are
        appropriate. Other sources are the pilot or public study that a value was estimated from, or
        `calculated`. The notes at the end are intended for you, not for the application.

        Returns:
            The text, to print or copy.

        Examples:
            >>> import omnipower as op
            >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
            >>> print(study.estimate_sample_size(method="formula").summarize())
            The study requires 31 cases and 31 controls with usable data. The probability
            (power) of detecting a 1.5-fold difference is then 81%, using a t-test at a
            significance level of 5%. The parameters of the protein are assumed, not
            measured. Calculated by formula with omnipower 0.1.0.
            <BLANKLINE>
            Assumption              Value     Source
            Variation (cv)          0.6       chosen
            Size of the difference  1.5-fold  chosen
            Significance level      5%        default
            Dropout                 0%        default
        """
        return summarize(self)

    def to_dict(self, replicates: bool = False) -> dict[str, Any]:
        """Export everything needed to report or verify the plan, ready for `json.dump`.

        For a pilot, only the average and variation of each feature are included, not the values of individual
        participants.

        Args:
            replicates: Also include the outcome of every simulated study.

        Returns:
            The result, the underlying plan, and the versions of omnipower and numpy.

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
        score = self.design and self.design.predicts and (self.design.data if groups else self.design.x)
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
            lines = [f"n = {self.n} {'participants' if score else 'with both measurements'}"
                     + (f" (recruit {self.n_recruited})" if self.n_recruited != self.n else "")]
        if score:
            training = " and ".join(f"{v}" for v in np.atleast_1d(score.given.get("gwas_n", 0)))
            lines[0] += (f", {score.folds}-fold cross-validation (training: {training})" if score.folds else
                         ", none of them in the GWAS")
            lines.append(f"  score: {score.basis()}")
        elif self.effect is not None:
            lines.append(f"  effect: {self.effect_name} = {self.effect:.3g}")
        for cutoff, c in self.by_cutoff.items():
            label = "power" if cutoff is None else f"power for |rho| >= {cutoff:g}"
            if isnan(c.power):
                lines.append(f"  {label}: undefined, no true association qualifies")
                continue
            ci = f" (95% CI {c.power_ci[0]:.1%} to {c.power_ci[1]:.1%})" if c.power_ci else ""
            lines.append(f"  {label}: {c.power:.1%}{ci}" + ("" if score else f", {c.n_targets} " + (
                f"changed {self.design.noun if self.design else 'feature'}(s)" if groups else
                "link(s)" if cutoff is None else "true association(s)")))
        if self.power_range:
            line = "  pilot uncertainty: power {:.0%} to {:.0%}".format(*self.power_range)
            if self.n_range:
                low, high = self.n_range
                line += f"; n needed {low} " + (f"to {high}" if high else "or more")
            lines.append(line)
        if self.fdr is not None:
            lines.append(f"  false discovery rate: {self.fdr:.1%}")
        noise = self.test or "assumes no assay noise"
        if self.effect_scale:
            noise = (f"beta is the change per copy in SDs of the {self.effect_scale} trait"
                     if self.effect_name == "beta" else f"rho is the {self.effect_scale} correlation")
        if score:
            test = self.design.test and "custom test" or (
                f"{'one' if self.design.one_sided else 'two'}-sided {self.test or 'linear regression'}")
            lines.append(f"  test: {test}, alpha {self.alpha:g}")
        else:
            lines.append(f"  {self.family_size} test(s), correction: {self.correction}, "
                         f"alpha {self.alpha:g}; {noise}")
        runs = f", {self.simulations} simulated studies" if self.simulations else ""
        lines.append(f"  method: {self.method}{runs}")
        return "\n".join(lines + [f"  note: {note}" for note in self.notes])

    __repr__ = __str__


@dataclass(frozen=True)
class PowerCurve:
    """The power at several sample sizes, from `Study.estimate_power_curve`.

    Attributes:
        results: One `Result` per size, in increasing order.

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
        """Find the smallest of these sizes that reaches the target power.

        `Study.estimate_sample_size` also evaluates the sizes in between.

        Args:
            power: Target power, between 0 and 1.
            cutoff: One of the requested `cutoffs`, if there are several.

        Returns:
            The size, defined as in `Result.n`, or `None` if no size is sufficient.

        Examples:
            >>> import omnipower as op
            >>> study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=1.5)
            >>> study.estimate_power_curve([20, 30, 40], method="formula").first_crossing(power=0.8)
            40
        """
        require(0 < power < 1, "power must be between 0 and 1, e.g. 0.8 for 80%")
        return next((r.n for r in self.results if r.at(cutoff).power >= power), None)

    def rows(self) -> list[dict[str, Any]]:
        """Return the curve as a table, for `pandas.DataFrame(curve.rows())`.

        Returns:
            One dict per size and cutoff, with the keys `n`, `cutoff`, `power`, `power_low` and `power_high`
            (95% confidence interval), `pilot_low` and `pilot_high` (uncertainty from the pilot),
            `p_any_target`, `n_targets`, `fdr` and `fwer`.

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
        """Plot the power curve. Requires matplotlib.

        Error bars show the simulation error: the 95% confidence interval of the power. The shaded band, for
        plans from a pilot, shows the uncertainty due to the small size of the pilot. Several `cutoffs` are
        drawn as separate lines.

        Consecutive calls draw into the same chart, to compare several curves. In a script,
        `matplotlib.pyplot.figure()` starts a new one.

        Args:
            ax: Matplotlib axes to draw into, such as one panel of a figure. Defaults to the current axes, or
                new ones.
            power: Height of the dashed target line, between 0 and 1. `None` for no line.
            label: Name of the curve in the legend.
            **style: Further arguments for matplotlib's `errorbar`, such as `color="black"`, `marker="s"`,
                `linestyle=":"`, `linewidth=2` or `capsize=0`.

        Returns:
            The matplotlib axes, for further changes or saving: `ax.set_title("IL-6")`, `ax.set_xlim(0, 100)`,
            `ax.figure.savefig("power.pdf")`.

        Raises:
            ImportError: If matplotlib is not installed.

        Examples:
            >>> import omnipower as op
            >>> for fold in (1.5, 2):
            ...     study = op.plan_comparison(op.Proteomics(cv=0.6), fold_change=fold)
            ...     curve = study.estimate_power_curve([10, 20, 30, 40], method="formula")
            ...     ax = curve.plot(label=f"{fold}-fold")
            >>> ax.get_xlabel()
            'Participants per group'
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
            name = "Pilot uncertainty"
            ax.fill_between(n, *np.transpose([r.power_range for r in self.results]), color=line.get_color(),
                            alpha=.2, linewidth=0, label=None if name in ax.get_legend_handles_labels()[1] else name)
        if power is not None:
            ax.axhline(power, color="gray", linestyle="--", linewidth=1)
        counts, before = self._counts(), ax.get_xlabel()
        if counts.lower() in before.lower():
            counts = before
        elif before:
            counts = f"{before} or {counts[0].lower()}{counts[1:]}"
        ax.set(xlabel=counts, ylabel="Power (proportion of true effects detected)", ylim=(-.02, 1.02))
        ax.yaxis.set_major_formatter("{x:.0%}")
        if ax.get_legend_handles_labels()[1]:
            ax.legend()
        return ax

    def _counts(self):
        """What n counts, for the axis."""
        last = self.results[-1]
        if last.n_controls is None:
            return "Pairs" if last.paired else "Participants with both measurements"
        if all(r.n_controls == r.n for r in self.results):
            return "Participants per group"
        fixed = last.design.n_controls
        controls = f"{fixed} controls" if fixed else f"{last.design.ratio:g} controls each"
        return f"{'Treated participants' if last.paired else 'Cases'} (plus {controls})"
