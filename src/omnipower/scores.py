"""Polygenic scores: one number per person that sums up many variants."""

from collections.abc import Callable, Mapping
from math import ceil, log, sqrt
from numbers import Real

import numpy as np
from scipy.stats import norm

from .layers import Normal, require
from .study import Study, plan_comparison, plan_correlation


class _Copies:
    """A score as the sum of copies of its variants, which cases have more or less often."""

    MOST = 50       # the strongest variants are drawn one by one; the rest add up to nearly normal

    def __init__(self, weights, controls, cases):
        order = np.argsort(-controls * (1 - controls) * weights**2, kind="stable")
        self.weights, self.controls, self.cases = weights[order], controls[order], cases[order]

    def moments(self, share, part=slice(None)):
        """Mean and variance over people, given how common the alleles are."""
        w, f = self.weights[part], share[part]
        return 2 * f @ w, 2 * (f * (1 - f)) @ w**2

    @property
    def kurtosis(self):
        """Above 0 if a few people are far from the rest, as with rare variants."""
        one = 2 * self.controls * (1 - self.controls)
        return (one * (1 - 3 * one)) @ self.weights**4 / self.moments(self.controls)[1]**2

    def draw(self, n, rng, cases=False):
        """The scores of n people, in SDs of controls from their mean."""
        share = self.cases if cases else self.controls
        few = share[:self.MOST]
        score = rng.binomial(2, few, (n, len(few))) @ self.weights[:self.MOST]
        if len(share) > self.MOST:
            mean, variance = self.moments(share, slice(self.MOST, None))
            score = score + rng.normal(mean, np.sqrt(variance), n)
        mean, variance = self.moments(self.controls)
        # Rounded so that people with the same copies have exactly the same score.
        return np.round((score - mean) / np.sqrt(variance), 12)[:, None]


def _share(value, name, example, most=1):
    require(isinstance(value, Real) and 0 < value <= most,
            f"{name} must be above 0 and at most {most:g}, e.g. {example}; got {value!r}")


class PolygenicScore(Normal):
    """A polygenic score (PGS, PRS): one number per person that sums up many variants. For `plan_score`.

    Say how good the score is in one of five ways: `r2`, `heritability`, `odds_ratio`, `odds_ratios` or
    `betas`. What a GWAS should give, with `heritability`, is a best case.

    Args:
        r2: Share of the trait that the score explains: 0.05 means 5%. With `prevalence`, of the liability
            behind the disease, as usually published.
        heritability: Share of the trait that all common variants together explain. With `gwas_n` it tells how
            good a score from that GWAS can be.
        gwas_n: With `heritability`: size of the GWAS behind the score. The number of people, or for a disease
            `(cases, controls)`.
        odds_ratio: For a disease: odds ratio per SD of the score, as score papers report it.
        odds_ratios: For a disease: odds ratio per copy of each variant in the score: `{"rs1": 1.2}`. The
            variants should be independent. If they were picked for being significant, their effects are too
            large; see `shrink_effects`.
        betas: For a trait: change per copy of each variant in SDs of the trait: `{"rs1": 0.3}`.
        maf: With `odds_ratios` or `betas`: how common each allele is, for the same variants:
            `{"rs1": 0.25}`. For odds ratios, the allele whose copies the ratio counts, so it can be
            above 0.5. For betas either allele will do.
        prevalence: For a disease, with `r2` or `heritability`: share of people who get it, at most 0.5.
        variants: With `heritability`: number of independent variants in the genome. 60,000 suits common
            variants in Europeans.
        portability: Share of the r2 that is left in the people of your study, if their ancestry differs from
            that of the GWAS: 0.5 means half. Above 0 and at most 1.

    Attributes:
        r2: Share of the trait that the score explains in the people of your study, worked out from what you
            gave. `None` for a disease described by odds ratios.

    Raises:
        ValueError: If you give none or several of the five ways, or numbers that can't be right.

    Examples:
        >>> import omnipower as op
        >>> trait = op.PolygenicScore(r2=0.05)
        >>> op.plan_score(trait).estimate_sample_size(method="formula").n
        154
        >>> disease = op.PolygenicScore(heritability=0.24, prevalence=0.01,
        ...                             gwas_n=(20_000, 40_000))
        >>> f"{disease.r2:.1%}"
        '6.7%'
    """

    noun = "score"
    linear = True
    copies = None       # from odds_ratios or betas: _Copies

    def __init__(self, *, r2: float | None = None, heritability: float | None = None,
                 gwas_n: int | tuple[int, int] | None = None, odds_ratio: float | None = None,
                 odds_ratios: Mapping[str, float] | None = None, betas: Mapping[str, float] | None = None,
                 maf: Mapping[str, float] | None = None, prevalence: float | None = None,
                 variants: float = 60_000, portability: float = 1.0) -> None:
        super().__init__(features=["score"])
        ways = dict(r2=r2, heritability=heritability, odds_ratio=odds_ratio, odds_ratios=odds_ratios,
                    betas=betas)
        require(sum(v is not None for v in ways.values()) == 1, f"give one of {', '.join(ways)}")
        by_variant = odds_ratios if betas is None else betas
        require((by_variant is None) == (maf is None), "maf goes with odds_ratios or betas, and they need it")
        require(gwas_n is None or heritability is not None, "gwas_n goes with heritability")
        require(prevalence is None or r2 is not None or heritability is not None,
                "prevalence goes with r2 or heritability; an odds ratio needs none")
        require(isinstance(variants, Real) and variants >= 10, "variants must be at least 10")
        _share(portability, "portability", 0.5)
        self.disease = prevalence is not None or odds_ratio is not None or odds_ratios is not None
        self.heritability, self.prevalence = heritability, prevalence
        self.variants, self.portability = variants, portability
        self.r2 = self.cohens_d = None
        self.given = {k: v for k, v in dict(ways, gwas_n=gwas_n, maf=maf, prevalence=prevalence,
                                            variants=heritability and variants,
                                            portability=portability).items() if v is not None}
        if prevalence is not None:
            _share(prevalence, "prevalence", 0.01, most=0.5)
            # How far apart cases and controls are in liability, in SDs.
            self.gap = norm.pdf(norm.isf(prevalence)) / (prevalence * (1 - prevalence))

        if odds_ratio is not None:
            require(isinstance(odds_ratio, Real) and odds_ratio > 0 and odds_ratio != 1,
                    "odds_ratio must be above 0, and not 1, which means no effect")
            self.cohens_d = log(odds_ratio) * sqrt(portability)
        elif by_variant is not None:
            weights, f = self._read_variants(by_variant, maf)
            # Where the score carries over in part, its variants differ less between the groups.
            odds = np.exp(weights * sqrt(portability)) if self.disease else 1
            self.copies, self.drives = _Copies(weights, f, f * odds / (1 - f + f * odds)), True
            (low, controls), (high, cases) = map(self.copies.moments, (self.copies.controls, self.copies.cases))
            if self.disease:
                average = (cases + controls) / 2
                self.cohens_d = float((high - low) / sqrt(average))
                self.uneven = cases / average, controls / average
            else:
                require(controls < 1, "these betas explain more than all of the trait")
                self.r2 = float(controls * portability)
        elif r2 is not None:
            _share(r2, "r2", 0.05)
            self.r2 = r2 * portability
        else:
            _share(heritability, "heritability", 0.3)
            if gwas_n is not None:
                self.r2 = heritability / (1 + variants / (self._people(gwas_n) * heritability)) * portability
        if self.r2 is not None and heritability is not None:
            self.note = (f"the score explains {self.r2:.1%} of the {'liability' if self.disease else 'trait'} at "
                         "best: that is what theory expects of this GWAS. For schizophrenia it "
                         "expects 11%, and 7% was found")
        if self.r2 is not None and self.disease:
            self.cohens_d = self._difference()

    def _read_variants(self, effects, maf):
        """Per variant, the effect of a copy on the trait or the log odds, and how common it is."""
        name = "odds_ratios" if self.disease else "betas"
        require(isinstance(effects, Mapping) and isinstance(maf, Mapping) and set(effects) == set(maf),
                f"{name} and maf must be dicts with the same variants")
        require(effects, f"{name} needs at least one variant")
        size, f = np.array([(effects[k], maf[k]) for k in effects], float).T
        require(((f > 0) & (f < 1)).all(), "maf must be between 0 and 1")
        require(np.isfinite(size).all() and (not self.disease or (size > 0).all()),
                f"{name} must be numbers" + (" above 0" if self.disease else ""))
        size = np.log(size) if self.disease else size
        require(size.any(), f"{name} has no variant with an effect")
        return size, f

    def normals(self, n, rng):
        """Not normal if made of a few variants, but with mean 0 and SD 1, as for Genotype."""
        return super().normals(n, rng) if self.copies is None else self.copies.draw(n, rng)

    def draw(self, n, rng, count_rng, effect):
        if self.copies is None or not np.all(effect == self.cohens_d):
            return super().draw(n, rng, count_rng, effect)
        return self.copies.draw(n, rng, cases=True)

    def variances(self, effect):
        return super().variances(effect) if self.copies is None or effect != self.cohens_d else self.uneven

    def _people(self, gwas_n):
        """The GWAS of a trait that would tell as much as this one."""
        if self.prevalence is None:
            require(np.ndim(gwas_n) == 0, "for (cases, controls), say how common the disease is: prevalence")
            require(isinstance(gwas_n, Real) and gwas_n >= 1, "gwas_n must be a number of people")
            return gwas_n
        require(np.shape(gwas_n) == (2,) and min(gwas_n) >= 1, "for a disease, gwas_n must be (cases, controls)")
        cases, controls = gwas_n
        return self.gap**2 * cases * controls / (cases + controls)

    def _difference(self):
        """How much higher the score of cases is, in SDs within the groups."""
        k, threshold = self.prevalence, norm.isf(self.prevalence)
        # Each group is a part cut off the liability, which narrows its scores a little.
        within = [1 - self.r2 * mean * (mean - threshold)
                  for mean in (self.gap * (1 - k), -self.gap * k)]
        return sqrt(self.r2) * self.gap / sqrt(sum(within) / 2)

    def estimate_gwas_size(self, r2: float, *, case_share: float = 0.5) -> int | tuple[int, int]:
        """How large must a GWAS be to give a score this good?

        For a score described by its `heritability`. A best case: real scores tend to do worse.

        Args:
            r2: Share of the trait that the score should explain in the people of your study: 0.05 means 5%.
                It must be below the heritability.
            case_share: For a disease: share of the GWAS that are cases, between 0 and 1.

        Returns:
            The number of people, or for a disease `(cases, controls)`.

        Raises:
            ValueError: If the score has no `heritability`, or `r2` is not below it.

        Examples:
            >>> import omnipower as op
            >>> height = op.PolygenicScore(heritability=0.5)
            >>> height.estimate_gwas_size(r2=0.2)
            80000
        """
        require(self.heritability is not None, "estimate_gwas_size needs PolygenicScore(heritability=...)")
        _share(r2, "r2", 0.05)
        r2, h2 = r2 / self.portability, self.heritability
        require(r2 < h2, f"r2 (divided by portability: {r2:.3g}) must be below the heritability of {h2:g}: no "
                         "score of common variants explains more")
        people = self.variants * r2 / (h2 * (h2 - r2))
        if self.prevalence is None:
            return ceil(people - 1e-6)
        require(isinstance(case_share, Real) and 0 < case_share < 1, "case_share must be between 0 and 1")
        total = people / (self.gap**2 * case_share * (1 - case_share))
        return ceil(total * case_share - 1e-6), ceil(total * (1 - case_share) - 1e-6)

    def __repr__(self):
        what = "liability" if self.disease else "trait"
        if self.r2 is not None:
            return f"PolygenicScore: explains {self.r2:.1%} of the {what}"
        if self.cohens_d is not None:
            return (f"PolygenicScore: cases score {abs(self.cohens_d):.2f} SDs "
                    f"{'higher' if self.cohens_d > 0 else 'lower'} than controls")
        return f"PolygenicScore: of a {what} with heritability {self.heritability:g}; add gwas_n to plan with it"

    def describe(self):
        return super().describe() | self.given


def plan_score(
        score: PolygenicScore, *, ratio: float | None = None, n_controls: int | None = None,
        alpha: float = 0.05, dropout: float = 0.0, test: Callable | None = None) -> Study:
    """Plan a study that tests whether a polygenic score predicts a trait or disease.

    A trait is tested by linear regression on the score, a disease by comparing the scores of cases and
    controls. Both are without covariates such as age, so this asks whether the score predicts at all, not
    whether it adds to them. The people must not have been in the GWAS.

    Args:
        score: A `PolygenicScore`, which says how good the score is and whether it is for a disease.
        ratio: For a disease: controls per case. 1 if left out.
        n_controls: For a disease: or a fixed number of controls that you already have.
        alpha: P-value below which the score counts as predicting.
        dropout: Share of the people recruited who end up without usable data: 0.15 means 15%.
        test: Your own analysis instead of the built-in test. For a disease `f(cases, controls)`, both dicts
            `{"score": values}`, that returns `{"score": p-value}`. For a trait `f(x, y, pairs)` with
            `x["score"]` and `y["trait"]`, that returns `{("score", "trait"): p-value}`.

    Returns:
        A `Study`. In its results, `n` counts cases for a disease, and people for a trait.

    Raises:
        ValueError: If `score` is not a `PolygenicScore`, has a `heritability` but no `gwas_n`, or is for a
            trait and you give `ratio` or `n_controls`.

    Examples:
        >>> import omnipower as op
        >>> disease = op.PolygenicScore(odds_ratio=1.5)
        >>> study = op.plan_score(disease, ratio=2)
        >>> result = study.estimate_sample_size(method="formula")
        >>> result.n, result.n_controls
        (73, 146)
    """
    require(isinstance(score, PolygenicScore), "plan_score needs a PolygenicScore, such as PolygenicScore(r2=0.05)")
    if score.disease and score.cohens_d is not None:
        return plan_comparison(score, cohens_d=score.cohens_d, ratio=ratio, n_controls=n_controls, alpha=alpha,
                               dropout=dropout, test=test)
    require(score.r2 is not None, "with heritability, also give gwas_n: the size of the GWAS")
    require(ratio is None and n_controls is None, "ratio and n_controls are for a disease; this score is for a trait")
    return plan_correlation(score, Normal(features=["trait"]), rho=sqrt(score.r2), alpha=alpha, dropout=dropout,
                            test=test)
