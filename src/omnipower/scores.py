"""Polygenic scores: one number per person that sums up many variants."""

from collections.abc import Mapping
from math import ceil, log, sqrt
from numbers import Real

import numpy as np
from scipy.stats import norm

from .layers import Normal, require
from .study import plan_comparison, plan_correlation


def _share(value, name, example, most=1):
    require(isinstance(value, Real) and 0 < value <= most,
            f"{name} must be above 0 and at most {most:g}, e.g. {example}; got {value!r}")


class PolygenicScore(Normal):
    """A polygenic score (PGS, PRS), for plan_score. Say how good it is in one of these ways:

    r2            share of the trait that it explains, e.g. 0.05 for 5%
    heritability  share of the trait that all common variants explain together, with
        gwas_n    the size of the GWAS behind the score: people, or (cases, controls)
    odds_ratio    of a disease, per SD of the score, as score papers report it
    odds_ratios   or per copy of each variant in the score, {variant: ratio}, with
        maf       how common each one is, {variant: frequency}; of either allele
    betas         the same for a trait: change per copy in SDs, {variant: beta}, with maf

    prevalence    for a disease, with r2 or heritability: share of people who get it. Both are then
                  of the liability behind the disease, as usually published
    variants      with heritability: how many independent ones the genome has. 60,000 suits common
                  variants in Europeans
    portability   share of r2 that is left in the people of your study, if their ancestry differs
                  from that of the GWAS (1)

    What a GWAS should give is a best case. Effects per variant should be from independent variants,
    and are too large if they were picked for being significant: see shrink_effects.
    """

    linear = True

    def __init__(self, *, r2=None, heritability=None, gwas_n=None, odds_ratio=None, odds_ratios=None,
                 betas=None, maf=None, prevalence=None, variants=60_000, portability=1.0):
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
            explained = self._explained(by_variant, maf) * portability
            if self.disease:
                self.cohens_d = sqrt(explained)
            else:
                self.r2 = explained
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

    def _explained(self, effects, maf):
        """Variance of the sum over the variants, on the scale of the trait or the log odds."""
        name = "odds_ratios" if self.disease else "betas"
        require(isinstance(effects, Mapping) and isinstance(maf, Mapping) and set(effects) == set(maf),
                f"{name} and maf must be dicts with the same variants")
        require(effects, f"{name} needs at least one variant")
        size, f = np.array([(effects[k], maf[k]) for k in effects], float).T
        require(((f > 0) & (f < 1)).all(), "maf must be between 0 and 1")
        require(np.isfinite(size).all() and (not self.disease or (size > 0).all()),
                f"{name} must be numbers" + (" above 0" if self.disease else ""))
        total = float((2 * f * (1 - f) * (np.log(size) if self.disease else size)**2).sum())
        require(total > 0, f"{name} has no variant with an effect")
        require(self.disease or total < 1, "these betas explain more than all of the trait")
        return total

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

    def estimate_gwas_size(self, r2, *, case_share=0.5):
        """How large a GWAS must be for its score to explain r2 of the trait in your study's people.

        Needs heritability. For a disease it returns (cases, controls), and case_share is the share
        of cases. A best case, as in PolygenicScore.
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

    def describe(self):
        return super().describe() | self.given


def plan_score(score, **options):
    """Plan a study that tests whether a polygenic score predicts a trait or disease.

    score     a PolygenicScore
    options   for a disease, those of plan_comparison: ratio, n_controls, alpha, dropout...
              for a trait, those of plan_correlation: alpha, dropout...

    A trait is tested by linear regression on the score, a disease by comparing the scores of cases
    and controls. Both without covariates such as age. The people must not have been in the GWAS.
    """
    require(isinstance(score, PolygenicScore), "plan_score needs a PolygenicScore, such as PolygenicScore(r2=0.05)")
    if score.disease and score.cohens_d is not None:
        return plan_comparison(score, cohens_d=score.cohens_d, **options)
    require(score.r2 is not None, "with heritability, also give gwas_n: the size of the GWAS")
    return plan_correlation(score, Normal(features=["trait"]), rho=sqrt(score.r2), **options)
