# S6 round 2: held-out qualification of candidate C4 on `final2`

*The `fmincon` figures were removed from this report in December 2026.*

Frozen before the run: candidate C4 (commit `1c952c0`, Windows wheel SHA-256
`dceae711…7384e`), the `final2` set (16 problems never used for any tuning:
HS25, HS56, HS84, POLYQP_10/100, DISPATCH_5/20, CATENARY_10/40,
ELLIPSOID2_20/200, QUADSPHERE2_30/300, EXPFIT2_CLEAN/NOISY, TUBULAR_COLUMN),
targets `v3` (best-known entries set from a separate exact-derivative
reference run of all four solvers; TUBULAR_COLUMN's published 26.5313 was
beaten by a verified KKT point at 26.4995 and revised with a log entry).
Same laptop, single thread.

## Track A (defaults, finite differences) — `analysis-A.txt`

| solver | attained / 16 |
|---|---:|
| scipy-slsqp | 14 |
| **mincon** | **14** |

## Track C (exact derivatives) — `analysis-C.txt`

| solver | attained / 16 |
|---|---:|
| scipy-slsqp | 13 |
| **mincon** | **15** |

## Per-problem notes

* HS25: mincon and SLSQP both stop at the start (gradient ≈ 0 there); neither
  attains.
* ELLIPSOID2_200 (n = 200, one quadratic constraint): mincon attains but needs
  ~800 iterations / 166k evaluations (8 s); SLSQP attains with 117k.
  QUADSPHERE2_300: mincon 42k evaluations, not attained; SLSQP attains. This
  is the dense-BFGS-from-identity cluster (atlas #4/#13): the *guarded*
  initial scaling remains the candidate fix.

## Verdict against the contract

| criterion | round 1 (`s6-final`, C2) | round 2 (`s6v2-final2`, C4) |
|---|---|---|
| no invalid returned success on scorable problems | met (one on the diagnostic track, fixed) | met |
| beats SQP-type methods on evaluations | no | no |

The contract is not met at n = 16, and SciPy SLSQP remains cheaper in
evaluations on small dense problems. A
statistically separable superiority claim needs a larger held-out set than
16–24 problems.
