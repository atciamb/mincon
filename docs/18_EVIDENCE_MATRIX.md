# Literature and evidence matrix

Sources consulted for design decisions in this cycle, the claim each was used
for, and what the experiments here established. "Supported" means measured in
this repository; "assumed" means taken from the source and not re-measured.

| source | claim used | status here | implication |
|---|---|---|---|
| Wächter & Biegler (2006), IPOPT paper | filter line search, inertia correction, monotone mu schedule, bound push, E_mu scaling | implemented earlier; tolerance semantics re-measured (`s3-tolerance`) | IPOPT's 1e-8 default assumes exact derivatives; with forward FD the achievable stationarity is ~1e-7 |
| Nocedal, Wächter, Waltz (2009), adaptive barrier update strategies; Vanderbei & Shanno (LOQO) | LOQO centrality rule `sigma = 0.1 min(0.05(1-xi)/xi, 2)^3` | supported: 0.93× evaluations, +1 attainment on dev; needs a bounded fallback (25/82 runs) | keep as default; earlier fallback criterion is an open experiment |
| MathWorks fmincon documentation (R2025b) | defaults: OptimalityTolerance 1e-6, ConstraintTolerance 1e-6, MaxFunctionEvaluations 3000 (interior-point) / 100 n (sqp); `CheckGradients` stops the solve; SQP uses damped BFGS; interior-point default uses BFGS | from the documentation | track A keeps these defaults; the harness records them |
| Nocedal & Wright (2006) §6.1 eq. 6.20 | scale `B0` from the first curvature pair | **rejected** by ablation on 127 problems (`s4-bfgs-scaling-rejected`) | not uniformly better; keep as a guarded option idea |
| Powell (1978) damped BFGS | positive-definite updates on constrained problems | implemented earlier; assumed | — |
| Dolan & Moré (2002); Moré & Wild (2009) | performance profiles with failures kept; budget-dependent data profiles | implemented in `analyze.py` (profile points), data profiles not yet | — |
| Beiranvand, Hare, Lucet (2017) benchmarking best practice | preregistration, independent scoring, family-level uncertainty, exclusion ledger | followed: `docs/15_BENCHMARK_PROTOCOL_V2.md` | the contract failed honestly on the held-out set |
| Hock & Schittkowski (1981) | problem definitions and published optima | 89 transcribed; 44 cross-checked against an independent transcription; HS20/HS44/HS16/HS55 have alternative KKT points reached by local methods | targets for these are "published", not "the basin you will reach" |
| Adaptive finite-difference interval estimation (Shi, Xie, Xuan, Nocedal 2021) | error-aware step selection | not implemented; HS62 shows the need (13 evaluations exact vs 250–500 FD) | next increment candidate |
| Chiang & Zavala inertia-free regularization | inertia-free acceptance | not implemented; option remains a stub | unchanged |
| S2MPJ / CUTEst | large cross-language corpus | not acquired (declined earlier); replaced by the single-source SymPy corpus | held-out set is small (24); needs more families |
| Goldfarb & Idnani (1983); Powell (1985) | dual active-set QP: no phase 1, infeasibility certificate, finite termination for strictly convex problems, Givens-updated `J`/`R` factors | implemented (`mincon-qp`); 400 random QPs agree with an active-set enumeration; n = 300 simplex QP in 0.1 s | the QP is not the bottleneck of the SQP member |
| Fletcher (1985) Sℓ1QP; Gill, Murray, Saunders (2005) SNOPT elastic mode | one penalty parameter shared by the elastic QP and the merit function makes every QP step a descent direction for the merit | implemented; TORTURE_INFEASIBLE / INFEASIBLE_NL diagnosed `LocallyInfeasible` by the SQP member | no restoration phase needed in SQP |
| Nocedal & Wright (2006) rule (18.36); Byrd, Nocedal, Waltz (2008) steering | model-based penalty increase | implemented with a guard: only for significant violations, at most 100× per iteration; the unguarded rule sent ρ to 2.5e9 from a 5e-12 violation (HS13) | the guard is what makes the exact-penalty method usable near feasibility |
| Maratos (1978); Fletcher (1982); Mayne & Polak (1982); IPOPT `kappa_soc` | second-order correction restores unit steps near the solution | implemented, up to four corrections while the violation halves; HS46 7000 → 229 evaluations | one correction is not enough on rank-deficient constraints |
| SNOPT major step limit | bound the step per major iteration | implemented as an adaptive relative box on the QP; HS106 7962 → 1445 evaluations | fixed radius replaced by trust-region-style update |
| Boggs, Tolle, Wang (1982) | superlinear convergence needs the right curvature on the tangent space; a PD quasi-Newton matrix cannot represent negative curvature | supported: SLSQP converges to a saddle on HS33 (`r3-basins`); mincon's second-difference probe and escape reach the minimum | second-order check at termination for small null spaces |
| MathWorks fmincon documentation (R2025b), `sqp` algorithm page | merit function, Powell damping, strict bound feasibility, non-finite retreat, relaxed QP; `MaxFunctionEvaluations = 100·n`, `MaxIterations = 400` for sqp | from the documentation | — |
| IPOPT `nlp_scaling_min_value`; this study | gradient-based objective scaling from x₀ can make the scaled KKT test lenient by 1/σ_f | measured: false `Optimal` on BADSTART_DISC (σ_f = 2.5e-10); fixed by an unscaled relative stationarity guard plus rescale (`abl-i0`) | termination is judged in the user's units as well as the scaled ones |
