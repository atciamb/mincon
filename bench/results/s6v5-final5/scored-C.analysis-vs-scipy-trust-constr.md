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

## Paired comparison against `scipy-trust-constr` (metric for cost: total_model)

| solver | both | only solver | only baseline | neither | diff (pp) | 95% CI (family bootstrap) | geo-mean cost ratio solver/baseline (common) | 95% CI | n common |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| mincon | 12 | 1 | 0 | 0 | +7.7 | [+0.0, +23.1] | 0.19 | [0.06, 0.72] | 12 |
| mincon-ip | 11 | 1 | 1 | 0 | +0.0 | [-21.4, +21.4] | 0.26 | [0.07, 0.85] | 11 |
| mincon-sqp | 12 | 1 | 0 | 0 | +7.7 | [+0.0, +23.1] | 0.26 | [0.09, 0.76] | 12 |
| scipy-slsqp | 12 | 1 | 0 | 0 | +7.7 | [+0.0, +23.1] | 0.13 | [0.04, 0.34] | 12 |

## Performance profile points (total_model; fraction of problems solved within tau x best)

Withdrawn: these fractions were computed with `fmincon` arms in the comparison set.

## Non-ok records (timeouts, crashes, errors) — all kept as failures above

