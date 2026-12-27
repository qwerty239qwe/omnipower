"""What an estimate returns."""

from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from math import isnan, sqrt

import numpy as np

from .layers import require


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
    power: float                # mean sensitivity: share of targets found
    power_ci: tuple | None      # 95%, simulation error only
    p_any_target: float | None  # chance of finding at least one target
    n_targets: float            # an average if randomly placed links make it vary


@dataclass(frozen=True, repr=False)
class Result:
    n: int                      # complete pairs of measurements, or cases
    n_total: int
    n_recruited: int | dict     # before dropout, on average; by group in a comparison
    effect: float | None        # None when pairs or features have their own effects
    effect_scale: str | None
    family_size: int
    correction: str
    alpha: float
    method: str
    simulations: int | None
    fdr: float | None           # expected share of findings that are false
    fdr_ci: tuple | None
    fwer: float | None          # chance of any false finding
    p_any_rejection: float | None
    by_cutoff: dict             # cutoff -> CutoffResult; None = the links you specified
    unavailable: dict           # field -> why it is None
    notes: tuple = ()
    tried: tuple = ()           # every n searched; those far off had fewer simulations
    crossing: "Result | None" = None  # the search result that chose this n
    confirmed: bool | None = None     # did a fresh run reach the target too?
    effect_name: str = "rho"
    n_controls: int | None = None     # None unless comparing groups
    power_range: tuple | None = None  # what the power could be, given how small the pilot is
    n_range: tuple | None = None      # the same for a searched n; None at the end: out of reach
    paired: bool = False              # measured twice: n counts pairs, or the treated people
    test: str | None = None           # the test used, when comparing groups
    seed: int | None = None
    confirming: bool = False          # used the separate random numbers of a confirmation run
    replicates: dict | None = field(default=None, compare=False)    # score -> one value per simulated study
    design: object = field(default=None, compare=False)

    def at(self, cutoff=None):
        """Results for one cutoff; the only one if there is just one."""
        if cutoff is None and len(self.by_cutoff) == 1:
            return next(iter(self.by_cutoff.values()))
        if cutoff not in self.by_cutoff:
            raise ValueError(f"no such cutoff; choose with by_cutoff[...] from {list(self.by_cutoff)}")
        return self.by_cutoff[cutoff]

    @property
    def power(self):
        return self.at().power

    def to_dict(self, replicates=False):
        """Everything needed to report this plan or check it later, for json.dump.

        Of a pilot it holds only the averages and spreads per feature, no person's values.
        replicates: also the scores of every simulated study.
        """
        try:
            package = version("omnipower")
        except PackageNotFoundError:
            package = None

        def score(key):
            values = np.array((self.replicates or {}).get(key, ()), float)
            values = values[~np.isnan(values)]
            return float(values.std(ddof=1) / sqrt(len(values))) if len(values) > 1 else None

        out = {"omnipower": package, "numpy": np.__version__, "design": self.design.describe()}
        out |= {k: getattr(self, k) for k in (
            "method", "simulations", "seed", "confirming", "n", "n_controls", "n_total", "n_recruited",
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
    results: tuple  # one Result per n, ascending

    def first_crossing(self, power=0.8, cutoff=None):
        """Smallest n tried that reaches the power, or None."""
        require(0 < power < 1, "power must be between 0 and 1, e.g. 0.8 for 80%")
        return next((r.n for r in self.results if r.at(cutoff).power >= power), None)

    def rows(self):
        """Plain dicts, one per n and cutoff, e.g. for pandas.DataFrame."""
        return [{"n": r.n, "cutoff": cutoff, "power": c.power,
                 "power_low": c.power_ci and c.power_ci[0],
                 "power_high": c.power_ci and c.power_ci[1],
                 "pilot_low": r.power_range and r.power_range[0],
                 "pilot_high": r.power_range and r.power_range[1],
                 "p_any_target": c.p_any_target, "n_targets": c.n_targets,
                 "fdr": r.fdr, "fwer": r.fwer}
                for r in self.results for cutoff, c in r.by_cutoff.items()]
