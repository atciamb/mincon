# Basin study (plan §4 S-B), September 11, 2026

*The `fmincon` figures were removed from this report in December 2026.*

Question: when a solver returns a feasible point whose objective is not the
published minimum, is that a solver defect or a property of the problem?

Method (`bench/harness/second_order.py`): for every non-attained track-A
record of the development, validation and both held-out rounds with a
returned point (repeat 0; budget-exhausted records excluded), recover
sign-structured multipliers on the active set from the corpus' exact
derivatives, then run Lagrange–Newton iterations on that active set with the
exact Hessian of the Lagrangian (`newton_polish`, n ≤ 100), and classify the
polished point by the smallest eigenvalue of the projected Hessian on the null
space of the strongly active constraint gradients. "Moved" is the relative
∞-norm distance from the returned point to the polished one. Files:
`classification.jsonl` (raw classification of returned points),
`polished.jsonl` (before/after polishing).

## Results

| problem | solver(s) | returned f | published | moved | verdict |
|---|---|---|---|---|---|
| HS2 | SLSQP | 4.9412 | 0.0504 | 3e-8 | **strict local minimum** (x₂ at its bound, projected curvature 1191) |
| HS16 | mincon, SLSQP | 3.9821 | 0.25 | 3e-6 | **strict local minimum** on the boundary of c₁ (curvature 346) |
| HS20 | mincon, SLSQP | 40.1987 | 38.1987 | 2e-8 | **strict local minimum** (vertex, two active constraints in two variables); the published value is a different vertex |
| HS55 | mincon | 6.6667 | 6.3333 | 3e-8 | **strict local minimum** (vertex of the polytope, nonconvex objective) |
| HS108 | mincon | −0.67498 | −0.86603 | 3e-6 | **strict local minimum** (curvature 0.12–0.28) |
| HS33 | SLSQP | −4.0 | −4.5858 | 1e-11 | **saddle point**: KKT holds, projected Hessian has eigenvalue −0.5 in the critical cone (one weakly active constraint). SLSQP stopped at a saddle; mincon (interior point) attains. |
| HS25 | mincon, SLSQP | 32.835 | 0 | 2e-2 | **flat start**: gradient 1e-8 and Hessian ~1e-19 at x₀; both stop within three iterations. Degenerate stationary region, not a basin choice. |
| HS57 | SLSQP | 0.03065 | 0.02846 | 1.2 | **asymptotically flat**: the polish drifts along x₂ → ∞ with the projected curvature → 0; a KKT point in the limit only (atlas cluster 5) |
| RANKLOSS_JAC | SLSQP | 1.0279 | 1.0 | 0.17 | **accuracy at a degenerate constraint** (∇h = 0 at x*): stopped 0.17 away; polishing reaches the solution. mincon attains. |
| UNITS | SLSQP | 5.0 | 0.5 | 4e-22 | **scaling-degenerate KKT point**: exact stationarity, projected curvature 4e-12; the published minimum is 1.5e6 units away along x₂ |
| UNITS | mincon | 5.009 | 0.5 | — | near the same point; the residual 1.5e4 in x₁ is the forward-difference error (f″ ≈ 2e12 at h = 1.5e-8). With `scaling = none` mincon reaches f = 0.50003 (attained) in 101 evaluations — a path effect, not a certificate. |
| BADSTART_DISC | mincon | 6.3751 | 0.04567 | 0.5 | **defect (D9)**: not a KKT point (exact gradient (87, −50), constraint slack 3.4e-3, reported multiplier 2165). Reproduced with the wheel: the gradient-based objective scale is 2.5e-10 (set from ‖∇f(x₀)‖ ≈ 4e11 at x₀ = (1000, −1000)), so the scaled KKT test accepts an unscaled stationarity residual of 87. With `scaling = none` mincon attains the published minimum (0.0456749, 208 evaluations). |
| QUADSPHERE2_300 | mincon | 0.038453 | 0.037773 | — | same mechanism as D9 in a milder form: objective scale 0.05 and finite-difference error (a_i up to 1e3) make the scaled test accept a 6.8e-4 relative stationarity residual; `scaling = none` gives f = 0.0377748 (attained) at 2.8× the evaluations |

Reference points: every published `ref_x` in the corpus that was checked
classifies as a strict local minimum or as a degenerate KKT point of the kind
described above; no target was found to be wrong.

## Answers

1. **Landing in a different basin is not a defect** when the returned point is
   a KKT point with positive projected curvature: HS2, HS16, HS20, HS55
   (vertex) and HS108 are all strict local minima. Which basin a local method
   reaches from a given start is a property of the path, and the published
   value is often just the best of several minima Hock and Schittkowski knew
   about. These are correctly reported as "not attained" by the protocol and
   should not be reported as failures of the solver; the honest thing a solver
   can say is "local minimum".

2. **One returned point was not a KKT point and was reported as optimal:**
   mincon on BADSTART_DISC (defect D9, mechanism established, fix to be
   measured). It is a false success claim, and only the oracle caught it. D9 also explains mincon's premature stop on QUADSPHERE2_300.

3. **SQP codes with a positive-definite quasi-Newton matrix can stop at a
   saddle** (HS33: SLSQP). An SQP member for mincon needs
   this in its design: at termination with exact or finite-difference
   curvature available, a negative-curvature check on the critical cone, or
   at least a note that no second-order test was made.

4. **Flat and asymptotically flat problems (HS25, HS57, UNITS)** are
   tolerance phenomena: the first-order conditions hold to 1e-8 at points far
   from the published minimum. The remedy is a note, not a different answer:
   "converged at the starting point" (HS25: zero iterations with a tiny
   gradient), "iterates far from the start" (HS57, already implemented),
   "problem badly scaled" (UNITS: the derivative error estimate exceeds the
   gradient in some coordinate).

5. **Multi-start is not justified as a default** by this corpus: the six
   basin cases are 4 % of the problems, every solver shares most of them, and
   a restart policy would cost evaluations on the other 96 %. Offered as an
   option later if a user asks; not part of this phase.

## Follow-up recorded in the plan

* D9 (termination in scaled units only): fix and ablate before the SQP work;
  candidates are an unscaled relative stationarity guard and a drift-triggered
  rescale. Regression fixtures: BADSTART_DISC from (1000, −1000) must not
  report `Optimal` at f = 6.375; QUADSPHERE2_300 must attain.
* Atlas cluster 6 to be corrected: BADSTART_DISC moves from "legitimate local
  minimum" to D9.
* SQP design: second-order check at termination (HS33).
