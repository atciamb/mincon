# Analysis of bench\results\s4-c2-val\scored-C.jsonl

24 problems, solvers: mincon, scipy-slsqp; duplicates overwritten: 0

## Target attainment (feasible to 1e-6 and objective within the frozen relative tolerance)

| solver | attained | of | rate | KKT (supplied) | KKT (recovered) | timeouts/crashes/errors |
|---|---:|---:|---:|---:|---:|---:|
| mincon | 23 | 24 | 0.958 | 18 | 18 | 0 |
| scipy-slsqp | 22 | 24 | 0.917 | 0 | 11 | 0 |

## Attainment by family

| family | n | mincon | scipy-slsqp |
|---|---:|---:|---:|
| adversarial | 6 | 5/6 | 5/6 |
| engineering | 3 | 3/3 | 2/3 |
| hs | 12 | 12/12 | 12/12 |
| quadsphere | 3 | 3/3 | 3/3 |

## Paired comparison against `fmincon-interior-point` (metric for cost: total_model)

Withdrawn: this comparison was against an `fmincon` arm.

## Performance profile points (total_model; fraction of problems solved within tau x best)

Withdrawn: these fractions were computed with `fmincon` arms in the comparison set.

## Non-ok records (timeouts, crashes, errors) — all kept as failures above

