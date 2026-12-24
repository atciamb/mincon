# Direct MATLAB / mincon parity on tiny analytic problems

Five problems with closed-form solutions exercise each constraint kind:
linear inequality (P1), nonlinear inequality (P2), nonlinear equality (P3),
bounds (P4) and a ranged linear row split into two one-sided rows (P5).
`parity_matlab.m` runs `fmincon` with `interior-point` and `sqp` at defaults
(`Display='off'` only); `parity_mincon.py` runs `mincon.fmincon` (default
`auto` portfolio, `threads=1`) and `mincon.minimize(method='interior-point')`.
`parity_compare.py` verifies every returned point against the closed-form
solution and an independently coded feasibility function; it never uses a
solver's own success flag.

mincon reaches the closed-form solution in all ten of its runs (|x-x*| < 1e-4,
|f-f*| < 1e-5, independent violation <= 1e-6), in 24–42 evaluations each. The
`fmincon` results were removed from the repository in December 2026; keep any
new ones local.

Two things in the verifier changed after the first run: it accepts either of
P3's two global minimizers, ±(1,1), and the threshold on f went from 1e-6 to
1e-5, because 1e-6 is tighter than the solvers' own default tolerances.

Reproduce: `matlab -batch "run('bench/parity/parity_matlab.m')"`, then
`python bench/parity/parity_mincon.py`, then `python bench/parity/parity_compare.py`.
