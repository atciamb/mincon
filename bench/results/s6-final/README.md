# S6: held-out qualification of candidate C2 (commit e173809 solver code)

*The `fmincon` figures were removed from this report in December 2026.*

Frozen before this run: candidate C2 (`8ec00bd` + S3 + S4 increments), the
corpus/split (`bench/corpus/manifest.json`), `targets_v1`, tolerances,
budgets (`docs/15_BENCHMARK_PROTOCOL_V2.md`). Wheel SHA-256
`c8a17848…5fcd49a` (`.local-research/wheels-c2`). Same laptop, single
thread, Balanced power plan.

Final split: 24 problems (14 Hock–Schittkowski, 2 adversarial, 3 ellipsoid
projections, 2 portfolio QPs, 3 engineering designs); 22 scorable — the two
portfolio instances have best-known targets that were still pending, so they
count in neither denominator.

## Track A (defaults, finite differences) — `analysis-A.txt`

| solver | attained / 22 |
|---|---:|
| scipy-slsqp | 20 |
| **mincon (auto)** | **19** |

## Track C (exact gradients and Jacobians) — `analysis-C.txt`

| solver | attained / 22 |
|---|---:|
| scipy-slsqp | 19 |
| **mincon** | **20** |

## Diagnostic track (`../s6-diagnostic`)

| problem | mincon | scipy-slsqp |
|---|---|---|
| INFEASIBLE_LIN | −4 locally infeasible ✓ | "incompatible" ✓ |
| INFEASIBLE_NL | 0 iteration limit ✗ | 8 line search ✗ |
| UNBOUNDED_PAR | **1 "optimal" at x ≈ (8.6e9, 7e19)** ✗✗ | 9 iteration limit ✗ |

The UNBOUNDED_PAR result is a false success claim under the protocol's
definition (a usable exit that is not a solution). It is fixed after this run
(`unbounded_along_a_parabola_is_not_reported_optimal`): a usable exit more
than 1e6× farther from the start than `max(1, ||x0||)` with an objective that
fell by more than 1e6× reports `Unbounded`. INFEASIBLE_NL is an open item
for both solvers here.

## Verdict against the preregistered contract (§6 of the protocol)

1. Invalid returned-success points: **1** (UNBOUNDED_PAR, diagnostic track);
   none on the 82 + 24 + 24 scorable problems. Fixed after the run; the fix
   changes no non-diverging fixture or development result (fixture gate
   54/54, evaluation totals unchanged), but the held-out run above is for
   the code *before* the fix.
2. The held-out set contains cases the development work never saw: HS63 (the
   adaptive barrier stalls; monotone would need 40 evaluations) and HS62
   (forward-difference noise on logarithmic terms; 13 evaluations with exact
   derivatives).
3. SLSQP attains one more than mincon on this split, with fewer evaluations.
   **mincon does not beat SQP-type methods on small dense problems**; it has
   no SQP.

**Conclusion.** The contract is not met. Per the protocol the former final
split is now development material; a new held-out set is required before any
superiority claim.
