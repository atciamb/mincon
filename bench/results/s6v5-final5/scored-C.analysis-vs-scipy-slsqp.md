# Analysis of <home>\OneDrive\Desktop\python_fmincon\mincon-research\bench\results\s6v5-final5\scored-C.jsonl

13 problems, solvers: mincon, mincon-ip, mincon-sqp, scipy-slsqp, scipy-trust-constr; duplicates overwritten: 0

## Target attainment (feasible to 1e-6 and objective within the frozen relative tolerance)

| solver | attained | of | rate | KKT (supplied) | KKT (recovered) | timeouts/crashes/errors |
|---|---:|---:|---:|---:|---:|---:|
| mincon | 13 | 13 | 1.000 | 6 | 12 | 0 |
| mincon-ip | 12 | 13 | 0.923 | 4 | 5 | 0 |
| mincon-sqp | 13 | 13 | 1.000 | 6 | 12 | 0 |
| scipy-slsqp | 13 | 13 | 1.000 | 0 | 3 | 0 |
| scipy-trust-constr | 12 | 13 | 0.923 | 0 | 2 | 0 |

## Attainment by family

| family | n | mincon | mincon-ip | mincon-sqp | scipy-slsqp | scipy-trust-constr |
|---|---:|---:|---:|---:|---:|---:|
| deconv | 2 | 2/2 | 1/2 | 2/2 | 2/2 | 2/2 |
| engineering3 | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| logistic | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| ncboxqp | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| noisyqp | 1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| pkfit | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| tcport | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 |

## Paired comparison against `scipy-slsqp` (metric for cost: total_model)

| solver | both | only solver | only baseline | neither | diff (pp) | 95% CI (family bootstrap) | geo-mean cost ratio solver/baseline (common) | 95% CI | n common |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| mincon | 13 | 0 | 0 | 0 | +0.0 | [+0.0, +0.0] | 1.55 | [0.78, 2.46] | 13 |
| mincon-ip | 12 | 0 | 1 | 0 | -7.7 | [-23.1, +0.0] | 2.04 | [1.57, 2.65] | 12 |
| mincon-sqp | 13 | 0 | 0 | 0 | +0.0 | [+0.0, +0.0] | 2.02 | [1.55, 2.58] | 13 |
| scipy-trust-constr | 12 | 0 | 1 | 0 | -7.7 | [-23.1, +0.0] | 7.64 | [2.92, 22.28] | 12 |

## Performance profile points (total_model; fraction of problems solved within tau x best)

Withdrawn: these fractions were computed with `fmincon` arms in the comparison set.

## Non-ok records (timeouts, crashes, errors) — all kept as failures above

