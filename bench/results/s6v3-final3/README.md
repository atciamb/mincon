# S6 round 3: held-out qualification of candidate C6 on `final3`

*The `fmincon` figures were removed from this report in December 2026.*

Frozen before the run: candidate C6 (commit `8ad564e`; Windows wheel SHA-256
`c75910af…1cc90`, built from that commit on the benchmark host — `cargo test`
clean, fixture gate 55/55 for `auto` and for the interior-point member, 54/55
for the SQP member alone (HS13, see `abl-sqp1`), Clippy and fmt clean); the
`final3` set (12 problems generated after C6 was frozen and never run by any
mincon build before this: NNLS_SIMPLEX_6/30/120, MAXENT_10/50/200,
LOGSUMEXP_10/20, ROSEN_SPHERE_4/10, SINFIT_CLEAN, HS114); targets `v4` (exact
or published references, two best-known from a 40-start reference at
generation; MATLAB/NumPy equivalence 3220 quantities, 0 mismatches). Same
laptop as every earlier round, single thread. Six solvers: the portfolio
(`mincon`), its two members alone (`mincon-ip`, `mincon-sqp`), `fmincon`
interior-point and sqp at defaults, SciPy SLSQP.

## Track A (defaults, finite differences) — `analysis-A.txt`

| solver | attained / 12 |
|---|---:|
| scipy-slsqp | 12 |
| mincon-ip (member alone) | 12 |
| mincon-sqp (member alone) | 12 |
| **mincon (portfolio)** | **12** |

mincon spends 80 059 evaluations on MAXENT_200 to reach `Optimal` (a separable
objective on 200 variables with a dense BFGS model, ≈ 400 iterations).

## Track C (exact derivatives) — `analysis-C.txt`

mincon, its two members and SLSQP all attain 12/12. On MAXENT_200 the interior-point member stopped at
the step tolerance (849 gradients, target attained), so the SQP member ran as
well under the new early-exit rule and the two together cost 2259.

mincon's wall time is 63–82 % model callbacks (the models are NumPy functions
compiled from SymPy), so on the two large problems the evaluation count is the
wall time.

## Reading

On twelve unseen problems mincon attains all twelve, and so do its two members
alone and SLSQP. The contract's evaluation interval (`docs/15` §6) is not met
at n = 12.

Per protocol this set is now development material; a fourth held-out round is
required for any further claim.
