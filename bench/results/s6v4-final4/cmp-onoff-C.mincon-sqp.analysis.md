# Analysis of bench/results/s6v4-final4/cmp-onoff-C.jsonl

11 problems, solvers: mincon, mincon-ip, mincon-ip@bfgs_rescale=0, mincon-sqp, mincon-sqp@bfgs_rescale=0, mincon@bfgs_rescale=0, scipy-slsqp; duplicates overwritten: 0

## Target attainment (feasible to 1e-6 and objective within the frozen relative tolerance)

| solver | attained | of | rate | KKT (supplied) | KKT (recovered) | timeouts/crashes/errors |
|---|---:|---:|---:|---:|---:|---:|
| mincon | 11 | 11 | 1.000 | 5 | 4 | 0 |
| mincon-ip | 11 | 11 | 1.000 | 5 | 4 | 0 |
| mincon-ip@bfgs_rescale=0 | 11 | 11 | 1.000 | 7 | 4 | 0 |
| mincon-sqp | 10 | 11 | 0.909 | 5 | 7 | 0 |
| mincon-sqp@bfgs_rescale=0 | 10 | 11 | 0.909 | 7 | 9 | 0 |
| mincon@bfgs_rescale=0 | 11 | 11 | 1.000 | 7 | 4 | 0 |
| scipy-slsqp | 11 | 11 | 1.000 | 0 | 0 | 0 |

## Attainment by family

| family | n | mincon | mincon-ip | mincon-ip@bfgs_rescale=0 | mincon-sqp | mincon-sqp@bfgs_rescale=0 | mincon@bfgs_rescale=0 | scipy-slsqp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| covqp | 3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| denselap | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| obstacle | 3 | 3/3 | 3/3 | 3/3 | 2/3 | 2/3 | 3/3 | 3/3 |
| snl | 3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |

## Paired comparison against `mincon-sqp@bfgs_rescale=0` (metric for cost: total_model)

| solver | both | only solver | only baseline | neither | diff (pp) | 95% CI (family bootstrap) | geo-mean cost ratio solver/baseline (common) | 95% CI | n common |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| mincon | 10 | 1 | 0 | 0 | +9.1 | [+0.0, +25.0] | 1.07 | [0.86, 1.39] | 10 |
| mincon-ip | 10 | 1 | 0 | 0 | +9.1 | [+0.0, +25.0] | 1.07 | [0.86, 1.39] | 10 |
| mincon-ip@bfgs_rescale=0 | 10 | 1 | 0 | 0 | +9.1 | [+0.0, +25.0] | 0.95 | [0.73, 1.11] | 10 |
| mincon-sqp | 10 | 0 | 0 | 1 | +0.0 | [+0.0, +0.0] | 1.07 | [0.77, 1.46] | 10 |
| mincon@bfgs_rescale=0 | 10 | 1 | 0 | 0 | +9.1 | [+0.0, +25.0] | 0.95 | [0.73, 1.11] | 10 |
| scipy-slsqp | 10 | 1 | 0 | 0 | +9.1 | [+0.0, +25.0] | 0.91 | [0.58, 1.63] | 10 |

## Performance profile points (total_model; fraction of problems solved within tau x best)

Withdrawn: these fractions were computed with `fmincon` arms in the comparison set.

## Non-ok records (timeouts, crashes, errors) — all kept as failures above

