"""How accurate and fast are the two engines, without any real data?

    uv run python validation/benchmark.py accuracy | errors | speed

accuracy: formula and simulation against other software. Reference values are from R 4.2.1, pwr 1.3.0
    (pwr.t.test, pwr.r.test, pwr.f2.test); for Fisher's test, from scipy over every possible table.
errors: false findings with and without real effects, per kind of data.
speed: seconds per estimate.
"""

import sys
import time

import numpy as np
from scipy.stats import binom, fisher_exact

import omnipower as op

N = op.Normal()


def fisher_reference(n, p, q):
    a, b = binom.pmf(range(n + 1), n, p), binom.pmf(range(n + 1), n, q)
    return sum(a[i] * b[j] for i in range(n + 1) for j in range(n + 1)
               if fisher_exact([[i, n - i], [j, n - j]])[1] <= .05)


def accuracy():
    def compare(d, **o):
        return op.plan_comparison(N, cohens_d=d, **o)

    def variant(maf, beta, **o):
        return op.plan_correlation(op.Genotype(maf), N, beta=beta, **o)
    yes_no = op.plan_comparison(op.Binary(.2), odds_ratio=4)
    cases = [
        ("two groups, d 0.8", compare(.8), 20, .6934), ("two groups, d 0.5", compare(.5), 64, .8015),
        ("two groups, d 0.3", compare(.3), 200, .8491),
        # pwr's d is that of the change; with within_person 0.5 both have the same SD
        ("pairs, d 0.8", compare(.8, paired=True, within_person=.5), 15, .8213),
        ("pairs, d 0.5", compare(.5, paired=True, within_person=.5), 34, .8078),
        ("pairs, d 0.3", compare(.3, paired=True, within_person=.5), 90, .8038),
        ("control arm, d 0.5", compare(.5, paired=True, control_arm=True, within_person=.5), 64, .8015),
        ("variant, maf 0.3, beta 0.4", variant(.3, .4), 100, .7573),
        ("variant, maf 0.5, beta 0.3", variant(.5, .3), 150, .7522),
        ("variant, maf 0.3, beta 0.2, 5e-8", variant(.3, .2, alpha=5e-8), 2320, .7952),
        ("yes/no, 20% to 50%", yes_no, 40, fisher_reference(40, .5, .2)),
        ("correlation 0.5 (reference: Pearson)", op.plan_correlation(N, N, rho=.5), 30, .8250),
        ("correlation 0.3 (reference: Pearson)", op.plan_correlation(N, N, rho=.3), 85, .8044),
        ("correlation 0.2 (reference: Pearson)", op.plan_correlation(N, N, rho=.2), 194, .8019),
        ("RNA-seq, 1.5-fold, mean 100, dispersion 0.2",
         op.plan_comparison(op.RNASeq(100, .2), fold_change=1.5), 25, None)]
    print("| Study | n | Reference | Formula | Simulation |\n|---|---:|---:|---:|---:|")
    for name, study, n, reference in cases:
        print(f"| {name} | {n} | {'' if reference is None else f'{reference:.3f}'} | "
              f"{study.estimate_power(n, method='formula').power:.3f} | "
              f"{study.estimate_power(n, simulations=10_000).power:.3f} |", flush=True)


def errors():
    rna, taxa = op.RNASeq(100, .3, 200), op.Microbiome(500, 1.5, 200)
    prot, cells = op.Proteomics(.5, 200), op.SingleCell(.5, .1, 100, features=200)
    low, some = op.Proteomics(.5, 200, missing=.3), op.Binary(.3, 200)
    genes, snps = op.Normal(features=20), op.Genotype(.3, 20)
    kinds = [("Proteomics", prot, {"fold_change": 1.5}), ("RNA-seq", rna, {"fold_change": 2}),
             ("Microbiome", taxa, {"fold_change": 5}), ("Single cells", cells, {"fold_change": 1.5}),
             ("30% too low to detect", low, {"fold_change": 1.5}), ("Yes/no", some, {"odds_ratio": 5})]
    rows = [(f"{name}, two groups", 20, op.plan_comparison(d, **{f"{k}s": {} for k in e}),
             op.plan_comparison(d, **e)) for name, d, e in kinds]
    rows += [("Proteomics, pairs", 20, *(op.plan_comparison(prot, paired=True, within_person=.5, **e)
                                         for e in ({"fold_changes": {}}, {"fold_change": 1.5}))),
             ("Proteomics, control arm", 20, *(op.plan_comparison(
                 prot, paired=True, control_arm=True, within_person=.5, **e)
                 for e in ({"fold_changes": {}}, {"fold_change": 1.5})))]
    for n in (25, 50, 100):
        rows.append((f"Correlation, 20 x 20, {n} people", n, op.plan_correlation(genes, genes, pairs={}),
                     op.plan_correlation(genes, genes, rho=.6)))
    rows.append(("Variants, 20 x 20", 100, op.plan_correlation(snps, genes, betas={}),
                 op.plan_correlation(snps, genes, beta=.7)))
    print("| Study | n | No effects: studies with a false finding | With effects: false share of findings | "
          "Power |\n|---|---:|---:|---:|---:|")
    for name, n, null, real in rows:
        a, b = null.estimate_power(n, simulations=4000), real.estimate_power(n, simulations=2000)
        print(f"| {name} | {n} | {a.fwer:.1%} | {b.fdr:.1%} | {b.power:.0%} |", flush=True)


def speed():
    def layers(p, q):
        return op.Proteomics(.5, p), op.Metabolomics(.6, q)
    big = op.RNASeq(np.geomspace(5, 5000, 10_000), .3)
    jobs = [
        ("Formula, one test: sample size", lambda: op.plan_correlation(N, N, rho=.4)
         .estimate_sample_size(method="formula")),
        ("Simulation, one test: sample size", lambda: op.plan_correlation(N, N, rho=.4).estimate_sample_size()),
        ("Correlation 20 x 30: sample size", lambda: op.plan_correlation(*layers(20, 30), rho=.5)
         .estimate_sample_size()),
        ("Correlation 268 x 266: sample size, 200 runs", lambda: op.plan_correlation(*layers(268, 266), rho=.5)
         .estimate_sample_size(simulations=200)),
        ("RNA-seq, 10,000 genes: power, 200 runs", lambda: op.plan_comparison(big, fold_change=2)
         .estimate_power(20, simulations=200)),
        ("Single cells, 1,000 genes: sample size, 200 runs", lambda: op.plan_comparison(
            op.SingleCell(.5, .1, 100, features=1000), fold_change=1.5).estimate_sample_size(simulations=200)),
        ("Million variants, Bonferroni, formula: sample size", lambda: op.plan_correlation(
            op.Genotype(.3, 1_000_000), N, beta=.2, correction="bonferroni")
         .estimate_sample_size(method="formula"))]
    print("| Task (1,000 runs per n unless given) | Seconds | n |\n|---|---:|---:|")
    for name, job in jobs:
        start = time.perf_counter()
        r = job()
        print(f"| {name} | {time.perf_counter() - start:.2f} | {r.n} |", flush=True)


{"accuracy": accuracy, "errors": errors, "speed": speed}[sys.argv[1]]()
