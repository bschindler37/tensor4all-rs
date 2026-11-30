# #1538 PR 1: truncate before materializing the factors

Raw evidence for the first #1538 follow-up (branch `perf/1538-truncate-before-materialize`,
measured at commit `f52f762d`, baseline `main` at `8f49f9c6`, post-#1557).

Harness: `docs/experiments/issue-1538/run.py` on this branch, unchanged; release, f64, one
thread, L = 16, 21 rounds (11 for χ ≥ 64), `nice -n 15`, Apple M3. Base and after were run
sequentially, one run per side, not interleaved; other work was present on the machine
(load average 2.69 → 2.26 during the base run, 4.32 → 2.84 during the after run;
`load-*.txt`).

Files: `results-base.csv`, `results-after.csv` (all arms, all χ and tolerances),
`harness-base.log`, `harness-after.log` (harness stdout).

Link dimensions, relative Frobenius error and max-abs error are identical in all 595 rows.
Median over the 17 tolerances of the treetn chain compress-only time, after / base
(simplett, untouched, as a noise reference):

| χ | compress ms base → after | compress ratio | chain total ratio | simplett ratio |
|---|---|---|---|---|
| 2 | 0.343 → 0.334 | 0.98 | 0.99 | 1.02 |
| 4 | 0.401 → 0.404 | 1.01 | 1.02 | 1.02 |
| 8 | 0.628 → 0.596 | 0.95 | 0.96 | 1.00 |
| 16 | 1.339 → 1.155 | 0.85 | 0.88 | 1.00 |
| 32 | 3.616 → 2.817 | 0.82 | 0.85 | 1.00 |
| 64 | 8.135 → 6.883 | 0.84 | 0.87 | 0.99 |
| 128 | 11.952 → 10.573 | 0.89 | 0.90 | 1.01 |

The small-χ rows are within noise.
