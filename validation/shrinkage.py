"""When does shrink_effects help? Simulated discoveries, with the truth known.

    uv run python validation/shrinkage.py

20,000 features are tested. Some have a real effect, and those that pass a false discovery rate of 5%
are reported. How large are the reported effects on average, as a multiple of the real ones? Rows: how
many features have an effect. Columns: how strong it is, as the z-score expected in the discovery study.
Effects are either all equally strong, or vary (normal, with this SD of z).
"""

import numpy as np
from scipy.stats import norm

import omnipower as op
from omnipower.simulation import reject

TESTS, STUDIES = 20_000, 8
STRENGTHS = 2, 3, 4, 5, 6.5
rng = np.random.default_rng(0)
print("reported / real, then corrected / real (share of the real effects found; share of all tests significant)")
for varied in (False, True):
    print("effects vary" if varied else "effects all alike")
    for share in (.001, .01, .1, .3, .6):
        cells = []
        for strength in STRENGTHS:
            sums, real_found, passed = np.zeros(3), 0, 0
            for _ in range(STUDIES):
                k = round(share * TESTS)
                true = np.zeros(TESTS)
                true[:k] = rng.normal(0, strength, k) if varied else strength
                z = rng.normal(true)
                p = 2 * norm.sf(np.abs(z))
                hit = np.flatnonzero(reject(p, .05, "bh"))
                if not len(hit):
                    continue
                # cohens_d of z / 100: any scale will do, as the correction is a share of the effect
                keep = hit[:: max(1, len(hit) // 200)]
                fixed = op.shrink_effects(cohens_ds={i: z[i] / 100 for i in keep},
                                          p_values={i: p[i] for i in keep}, cutoff=p[hit].max())
                sign, weight = np.sign(z[keep]), len(hit) / len(keep)
                sums += weight * np.array([(true[keep] * sign).sum(), np.abs(z[keep]).sum(),
                                           100 * np.sum(sign * [fixed[i] for i in keep])])
                real_found += (hit < k).sum() / k / STUDIES
                passed += len(hit) / TESTS / STUDIES
            cells.append(f"{sums[1] / sums[0]:.2f} {sums[2] / sums[0]:.2f} ({real_found:3.0%}; {passed:5.1%})"
                         if sums[0] > 0 else "nothing found")
        print(f"  {share:5.1%} real: " + " | ".join(f"{c:>26}" for c in cells), flush=True)
