# Analysis of ../results/s6v3-final3/scored-C.jsonl

12 problems, solvers: mincon, mincon-ip, mincon-sqp, scipy-slsqp; duplicates overwritten: 0

## Target attainment (feasible to 1e-6 and objective within the frozen relative tolerance)

| solver | attained | of | rate | KKT (supplied) | KKT (recovered) | timeouts/crashes/errors |
|---|---:|---:|---:|---:|---:|---:|
| mincon | 12 | 12 | 1.000 | 7 | 9 | 0 |
| mincon-ip | 12 | 12 | 1.000 | 8 | 7 | 0 |
| mincon-sqp | 12 | 12 | 1.000 | 5 | 12 | 0 |
| scipy-slsqp | 12 | 12 | 1.000 | 0 | 2 | 0 |

## Attainment by family

| family | n | mincon | mincon-ip | mincon-sqp | scipy-slsqp |
|---|---:|---:|---:|---:|---:|
| hs | 1 | 1/1 | 1/1 | 1/1 | 1/1 |
| logsumexp | 2 | 2/2 | 2/2 | 2/2 | 2/2 |
| maxent | 3 | 3/3 | 3/3 | 3/3 | 3/3 |
| nnls_simplex | 3 | 3/3 | 3/3 | 3/3 | 3/3 |
| rosen_sphere | 2 | 2/2 | 2/2 | 2/2 | 2/2 |
| sinfit | 1 | 1/1 | 1/1 | 1/1 | 1/1 |

## Paired comparison against `fmincon-interior-point` (metric for cost: total_model)

Withdrawn: this comparison was against an `fmincon` arm.

## Performance profile points (total_model; fraction of problems solved within tau x best)

Withdrawn: these fractions were computed with `fmincon` arms in the comparison set.

## Non-ok records (timeouts, crashes, errors) — all kept as failures above

