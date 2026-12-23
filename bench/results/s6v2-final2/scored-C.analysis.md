# Analysis of bench\results\s6v2-final2\scored-C.jsonl

16 problems, solvers: mincon, scipy-slsqp; duplicates overwritten: 0

## Target attainment (feasible to 1e-6 and objective within the frozen relative tolerance)

| solver | attained | of | rate | KKT (supplied) | KKT (recovered) | timeouts/crashes/errors |
|---|---:|---:|---:|---:|---:|---:|
| mincon | 15 | 16 | 0.938 | 11 | 13 | 0 |
| scipy-slsqp | 13 | 16 | 0.812 | 0 | 5 | 0 |

## Attainment by family

| family | n | mincon | scipy-slsqp |
|---|---:|---:|---:|
| catenary | 2 | 2/2 | 2/2 |
| dispatch | 2 | 2/2 | 2/2 |
| ellipsoid2 | 2 | 2/2 | 2/2 |
| engineering2 | 1 | 1/1 | 1/1 |
| expfit2 | 2 | 2/2 | 2/2 |
| hs | 3 | 2/3 | 1/3 |
| polyqp | 2 | 2/2 | 2/2 |
| quadsphere2 | 2 | 2/2 | 1/2 |

## Paired comparison against `fmincon-interior-point` (metric for cost: total_model)

Withdrawn: this comparison was against an `fmincon` arm.

## Performance profile points (total_model; fraction of problems solved within tau x best)

Withdrawn: these fractions were computed with `fmincon` arms in the comparison set.

## Non-ok records (timeouts, crashes, errors) — all kept as failures above

