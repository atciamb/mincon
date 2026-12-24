# Analysis of bench\results\s3-c1-dev\scored-C.jsonl

82 problems, solvers: mincon, mincon-ip, scipy-slsqp; duplicates overwritten: 0

## Target attainment (feasible to 1e-6 and objective within the frozen relative tolerance)

| solver | attained | of | rate | KKT (supplied) | KKT (recovered) | timeouts/crashes/errors |
|---|---:|---:|---:|---:|---:|---:|
| mincon | 77 | 81 | 0.951 | 57 | 66 | 0 |
| mincon-ip | 77 | 81 | 0.951 | 57 | 66 | 0 |
| scipy-slsqp | 71 | 81 | 0.877 | 0 | 37 | 0 |

## Attainment by family

| family | n | mincon | mincon-ip | scipy-slsqp |
|---|---:|---:|---:|---:|
| adversarial | 7 | 7/7 | 7/7 | 6/7 |
| chainrosen | 6 | 6/6 | 6/6 | 6/6 |
| expfit | 3 | 2/2 | 2/2 | 2/2 |
| hs | 63 | 59/63 | 59/63 | 54/63 |
| lqtraj | 3 | 3/3 | 3/3 | 3/3 |

## Paired comparison against `fmincon-interior-point` (metric for cost: total_model)

Withdrawn: this comparison was against an `fmincon` arm.

## Performance profile points (total_model; fraction of problems solved within tau x best)

Withdrawn: these fractions were computed with `fmincon` arms in the comparison set.

## Non-ok records (timeouts, crashes, errors) — all kept as failures above

