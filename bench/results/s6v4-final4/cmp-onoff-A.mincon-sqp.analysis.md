# Analysis of bench/results/s6v4-final4/cmp-onoff-A.jsonl

11 problems, solvers: mincon, mincon-ip, mincon-ip@bfgs_rescale=0, mincon-sqp, mincon-sqp@bfgs_rescale=0, mincon@bfgs_rescale=0, scipy-slsqp; duplicates overwritten: 0

## Target attainment (feasible to 1e-6 and objective within the frozen relative tolerance)

| solver | attained | of | rate | KKT (supplied) | KKT (recovered) | timeouts/crashes/errors |
|---|---:|---:|---:|---:|---:|---:|
| mincon | 9 | 11 | 0.818 | 0 | 0 | 0 |
| mincon-ip | 9 | 11 | 0.818 | 0 | 0 | 0 |
| mincon-ip@bfgs_rescale=0 | 9 | 11 | 0.818 | 1 | 0 | 0 |
| mincon-sqp | 9 | 11 | 0.818 | 1 | 2 | 0 |
| mincon-sqp@bfgs_rescale=0 | 9 | 11 | 0.818 | 2 | 3 | 0 |
| mincon@bfgs_rescale=0 | 9 | 11 | 0.818 | 1 | 0 | 0 |
| scipy-slsqp | 11 | 11 | 1.000 | 0 | 0 | 0 |

## Attainment by family

| family | n | mincon | mincon-ip | mincon-ip@bfgs_rescale=0 | mincon-sqp | mincon-sqp@bfgs_rescale=0 | mincon@bfgs_rescale=0 | scipy-slsqp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| covqp | 3 | 2/3 | 2/3 | 2/3 | 2/3 | 2/3 | 2/3 | 3/3 |
| denselap | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| obstacle | 3 | 2/3 | 2/3 | 2/3 | 2/3 | 2/3 | 2/3 | 3/3 |
| snl | 3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |

## Paired comparison against `mincon-sqp@bfgs_rescale=0` (metric for cost: total_model)

| solver | both | only solver | only baseline | neither | diff (pp) | 95% CI (family bootstrap) | geo-mean cost ratio solver/baseline (common) | 95% CI | n common |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| mincon | 9 | 0 | 0 | 2 | +0.0 | [+0.0, +0.0] | 1.57 | [1.26, 1.95] | 9 |
| mincon-ip | 9 | 0 | 0 | 2 | +0.0 | [+0.0, +0.0] | 1.53 | [1.15, 1.95] | 9 |
| mincon-ip@bfgs_rescale=0 | 9 | 0 | 0 | 2 | +0.0 | [+0.0, +0.0] | 1.27 | [1.05, 1.50] | 9 |
| mincon-sqp | 9 | 0 | 0 | 2 | +0.0 | [+0.0, +0.0] | 1.14 | [1.00, 1.54] | 9 |
| mincon@bfgs_rescale=0 | 9 | 0 | 0 | 2 | +0.0 | [+0.0, +0.0] | 1.26 | [1.04, 1.50] | 9 |
| scipy-slsqp | 9 | 2 | 0 | 0 | +18.2 | [+0.0, +33.3] | 1.01 | [0.44, 2.21] | 9 |

## Performance profile points (total_model; fraction of problems solved within tau x best)

Withdrawn: these fractions were computed with `fmincon` arms in the comparison set.

## Non-ok records (timeouts, crashes, errors) — all kept as failures above

