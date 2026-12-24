# Analysis of results/abl-c4/scored.jsonl

130 problems, solvers: c2-windows, mincon-ip, mincon-ip@fd_error_aware=false; duplicates overwritten: 0

## Target attainment (feasible to 1e-6 and objective within the frozen relative tolerance)

| solver | attained | of | rate | KKT (supplied) | KKT (recovered) | timeouts/crashes/errors |
|---|---:|---:|---:|---:|---:|---:|
| c2-windows | 119 | 127 | 0.937 | 77 | 100 | 0 |
| mincon-ip | 119 | 127 | 0.937 | 76 | 100 | 0 |
| mincon-ip@fd_error_aware=false | 119 | 127 | 0.937 | 78 | 100 | 0 |

## Attainment by family

| family | n | c2-windows | mincon-ip | mincon-ip@fd_error_aware=false |
|---|---:|---:|---:|---:|
| adversarial | 15 | 13/15 | 13/15 | 13/15 |
| chainrosen | 6 | 5/6 | 5/6 | 5/6 |
| ellipsoid | 3 | 2/3 | 2/3 | 2/3 |
| engineering | 6 | 6/6 | 6/6 | 6/6 |
| expfit | 3 | 2/2 | 2/2 | 2/2 |
| hs | 89 | 85/89 | 85/89 | 85/89 |
| lqtraj | 3 | 3/3 | 3/3 | 3/3 |
| portfolio | 2 | 0/0 | 0/0 | 0/0 |
| quadsphere | 3 | 3/3 | 3/3 | 3/3 |

## Paired comparison against `mincon-ip@fd_error_aware=false` (metric for cost: total_model)

| solver | both | only solver | only baseline | neither | diff (pp) | 95% CI (family bootstrap) | geo-mean cost ratio solver/baseline (common) | 95% CI | n common |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| c2-windows | 119 | 0 | 0 | 8 | +0.0 | [+0.0, +0.0] | 0.99 | [0.99, 1.00] | 119 |
| mincon-ip | 119 | 0 | 0 | 8 | +0.0 | [+0.0, +0.0] | 0.97 | [0.96, 1.01] | 119 |

## Performance profile points (total_model; fraction of problems solved within tau x best)

Withdrawn: these fractions were computed with `fmincon` arms in the comparison set.

## Non-ok records (timeouts, crashes, errors) — all kept as failures above

