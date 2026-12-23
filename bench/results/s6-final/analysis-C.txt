# Analysis of bench\results\s6-final\scored-C.jsonl

24 problems, solvers: mincon, scipy-slsqp; duplicates overwritten: 0

## Target attainment (feasible to 1e-6 and objective within the frozen relative tolerance)

| solver | attained | of | rate | KKT (supplied) | KKT (recovered) | timeouts/crashes/errors |
|---|---:|---:|---:|---:|---:|---:|
| mincon | 20 | 22 | 0.909 | 18 | 18 | 0 |
| scipy-slsqp | 19 | 22 | 0.864 | 0 | 13 | 0 |

## Attainment by family

| family | n | mincon | scipy-slsqp |
|---|---:|---:|---:|
| adversarial | 2 | 1/2 | 1/2 |
| ellipsoid | 3 | 3/3 | 2/3 |
| engineering | 3 | 3/3 | 2/3 |
| hs | 14 | 13/14 | 14/14 |
| portfolio | 2 | 0/0 | 0/0 |

## Paired comparison against `fmincon-interior-point` (metric for cost: total_model)

Withdrawn: this comparison was against an `fmincon` arm.

## Performance profile points (total_model; fraction of problems solved within tau x best)

Withdrawn: these fractions were computed with `fmincon` arms in the comparison set.

## Non-ok records (timeouts, crashes, errors) — all kept as failures above

