# Analysis of bench/results/s6v4-final4/scored-A.jsonl

11 problems, solvers: mincon, mincon-ip, mincon-sqp, scipy-slsqp; duplicates overwritten: 0

## Target attainment (feasible to 1e-6 and objective within the frozen relative tolerance)

| solver | attained | of | rate | KKT (supplied) | KKT (recovered) | timeouts/crashes/errors |
|---|---:|---:|---:|---:|---:|---:|
| mincon | 9 | 11 | 0.818 | 0 | 0 | 0 |
| mincon-ip | 9 | 11 | 0.818 | 0 | 0 | 0 |
| mincon-sqp | 9 | 11 | 0.818 | 1 | 2 | 0 |
| scipy-slsqp | 11 | 11 | 1.000 | 0 | 0 | 0 |

## Attainment by family

| family | n | mincon | mincon-ip | mincon-sqp | scipy-slsqp |
|---|---:|---:|---:|---:|---:|
| covqp | 3 | 2/3 | 2/3 | 2/3 | 3/3 |
| denselap | 2 | 2/2 | 2/2 | 2/2 | 2/2 |
| obstacle | 3 | 2/3 | 2/3 | 2/3 | 3/3 |
| snl | 3 | 3/3 | 3/3 | 3/3 | 3/3 |

## Paired comparison against `scipy-slsqp` (metric for cost: total_model)

| solver | both | only solver | only baseline | neither | diff (pp) | 95% CI (family bootstrap) | geo-mean cost ratio solver/baseline (common) | 95% CI | n common |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| mincon | 9 | 0 | 2 | 0 | -18.2 | [-33.3, +0.0] | 1.55 | [0.70, 2.96] | 9 |
| mincon-ip | 9 | 0 | 2 | 0 | -18.2 | [-33.3, +0.0] | 1.51 | [0.70, 2.73] | 9 |
| mincon-sqp | 9 | 0 | 2 | 0 | -18.2 | [-33.3, +0.0] | 1.13 | [0.49, 2.43] | 9 |

## Performance profile points (total_model; fraction of problems solved within tau x best)

Withdrawn: these fractions were computed with `fmincon` arms in the comparison set.

## Non-ok records (timeouts, crashes, errors) — all kept as failures above

