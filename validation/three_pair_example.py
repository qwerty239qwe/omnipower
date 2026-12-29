"""Three known links among 12 x 10 features, against an independent earlier simulation.

    uv run python validation/three_pair_example.py
"""
import omnipower as op

# n: (power at |rho| >= .30, at >= .40, FDR), from the first draft of the simulator
EARLIER = {25: (.077, .107, .076), 50: (.345, .469, .058), 75: (.581, .741, .045),
           100: (.728, .883, .055), 150: (.884, .983, .058), 200: (.950, .997, .045)}

study = op.plan_correlation(
    op.Normal(features=12), op.Normal(features=10),
    pairs={("X1", "Y1"): .30, ("X2", "Y2"): -.40, ("X3", "Y3"): .50})
curve = study.estimate_power_curve(list(EARLIER), cutoffs=[.30, .40], simulations=2000)

print("   n   >=.30 (earlier)   >=.40 (earlier)     FDR (earlier)")
worst = 0
for r in curve.results:
    a, b, fdr = EARLIER[r.n]
    pa, pb = r.by_cutoff[.30].power, r.by_cutoff[.40].power
    worst = max(worst, abs(pa - a), abs(pb - b))
    print(f"{r.n:4}   {pa:.3f} ({a:.3f})     {pb:.3f} ({b:.3f})     {r.fdr:.3f} ({fdr:.3f})")
print(f"largest power difference: {worst:.3f}")
assert worst < .04
