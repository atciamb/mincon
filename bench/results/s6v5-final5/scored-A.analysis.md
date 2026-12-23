# Analysis of bench/results/s6v5-final5/scored-A.jsonl

13 problems, solvers: mincon, mincon-ip, mincon-sqp, scipy-slsqp, scipy-trust-constr; duplicates overwritten: 0

## Target attainment (feasible to 1e-6 and objective within the frozen relative tolerance)

| solver | attained | of | rate | KKT (supplied) | KKT (recovered) | timeouts/crashes/errors |
|---|---:|---:|---:|---:|---:|---:|
| mincon | 12 | 13 | 0.923 | 4 | 8 | 0 |
| mincon-ip | 12 | 13 | 0.923 | 2 | 3 | 0 |
| mincon-sqp | 13 | 13 | 1.000 | 4 | 8 | 0 |
| scipy-slsqp | 13 | 13 | 1.000 | 0 | 3 | 0 |
| scipy-trust-constr | 11 | 13 | 0.846 | 0 | 1 | 1 |

## Attainment by family

| family | n | mincon | mincon-ip | mincon-sqp | scipy-slsqp | scipy-trust-constr |
|---|---:|---:|---:|---:|---:|---:|
| deconv | 2 | 1/2 | 1/2 | 2/2 | 2/2 | 1/2 |
| engineering3 | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| logistic | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| ncboxqp | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| noisyqp | 1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| pkfit | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| tcport | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 |

## Paired comparison against `mincon` (metric for cost: wall)

| solver | both | only solver | only baseline | neither | diff (pp) | 95% CI (family bootstrap) | geo-mean cost ratio solver/baseline (common) | 95% CI | n common |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| mincon-ip | 12 | 0 | 0 | 1 | +0.0 | [+0.0, +0.0] | 1.35 | [1.02, 1.98] | 12 |
| mincon-sqp | 12 | 1 | 0 | 0 | +7.7 | [+0.0, +23.1] | 1.08 | [0.82, 1.60] | 12 |
| scipy-slsqp | 12 | 1 | 0 | 0 | +7.7 | [+0.0, +23.1] | 1.23 | [0.89, 1.78] | 12 |
| scipy-trust-constr | 11 | 0 | 1 | 1 | -7.7 | [-23.1, +0.0] | 29.82 | [14.68, 64.62] | 11 |

## Performance profile points (wall; fraction of problems solved within tau x best)

Withdrawn: these fractions were computed with `fmincon` arms in the comparison set.

## Non-ok records (timeouts, crashes, errors) — all kept as failures above

- DECONV_200 / scipy-trust-constr: timeout: killed by supervisor after 211s (hard limit 210s)
