# #1538 PR 3 (per-bond bookkeeping): evidence

Branch `perf/1538-chain-per-bond-bookkeeping`, commit `920fd05d`, on PR 1 (#1562, `4f4ff7ef`).
PR 2 (fixed-layout product) was dropped; its effect is not part of any number here.

## Raw evidence (logs in this directory)
- `fmt.log`: `cargo fmt --all -- --check`, clean.
- `clippy.log`: `cargo clippy --jobs 2 -p tensor4all-treetn --all-targets -- -D warnings`, clean.
- `test-treetn.log`: full `cargo test --jobs 2 -p tensor4all-treetn -- --test-threads 2`
  (unit 818 passed / 3 ignored, integration targets, doctests 244 passed). The bit-identity tests
  `chain_compression::compression_cores_are_bit_identical_to_the_index_select_path_{f64,c64}` pass.
- `check-*.log`: the four scripts, all OK (implicit-engine ratchet 305 sites, unchanged).
- `rules-review-vs-pr1.log` (base = PR 1 branch): pass, no findings. `rules-review.log`
  (base `upstream/main`): pass; its one file-growth warning is `svd.rs` from PR 1, not this change.
- `results-pass{1,2}-{base,pr1,pr3}.csv`, `bench-driver.log`, `bench-stdout.log`,
  `load-*.txt`, `build-*.log`, `harness/` (harness `run.py`/`compress.rs` from fork branch
  `bench/1538-rerun-after-1557`, unmodified), `driver.py`, `analyze.py` -> `summary.md`.

## Benchmark protocol
Harness binary `issue1538_compress` built once per commit (release, `simplett-bridge`):
base = `1a9672f0` (post-#1557 `upstream/main`, also the merge-base of PR 1), PR 1 = `4f4ff7ef`,
this branch = `920fd05d`. Run with the harness's own arguments (L=16, 21 reps for chi<=32, 11 above,
17 tolerances, f64, 1 thread, `nice -n 15`). Instead of one whole run per commit, `driver.py`
interleaves the three binaries per chi, in two passes with reversed order (base,pr1,pr3 then
pr3,pr1,base) to cancel drift. Before every run: no cargo/rustc/cc/ld/issue1538/busy python process
and 1-minute load < 5.0 (a wait loop). Medians below are over the 17 tolerances of the
`treetn_pervalue_chain` arm; simplett (untouched) is the noise reference; it differed by up to ~3-6% between binaries in some cells.

## Observed
Link dimensions, relative Frobenius error and max-abs error are identical in all 1190 rows
(base vs PR 1 vs this branch, both passes).

PR3 / PR1, chain compress-only median (per pass), and pooled over tolerances and passes:

| chi | pass 1 | pass 2 | pooled median (min..max over tolerances/passes) | PR3 vs base (pass 1 / 2) |
|---|---|---|---|---|
| 2 | 0.89 | 0.88 | 0.89 (0.80..0.94) | 0.87 / 0.90 |
| 4 | 0.90 | 0.77* | 0.85 (0.44..0.95)* | 0.86 / 0.89 |
| 8 | 0.93 | 0.92 | 0.93 (0.84..1.02) | 0.88 / 0.89 |
| 16 | 0.86* | 0.96 | 0.95 (0.66..1.29)* | 0.84 / 0.84 |
| 32 | 1.00 | 0.98 | 0.99 | 0.80 / 0.77 |
| 64 | 1.00 | 1.01 | 0.99 | 0.70 / 0.84 |
| 128 | 1.04 | 1.03 | 1.01 | 0.93 / 0.88 |

Total (in + compress + out) PR3/PR1 follows the same pattern: 0.92 / 0.90 at chi=2, 0.92 / 0.93 at
chi=8, 0.99-1.01 at chi=32 and 1.00-1.06 at chi>=64. Full tables: `summary.md`.
Reading: about 10% faster compress-only at chi=2..8, where the fixed per-bond cost matters,
consistent in both passes and orders; no measurable change from chi=32 on (differences are within the
simplett noise of +-3-6%, e.g. simplett PR3/PR1 is 1.02-1.06 at chi=128). The chi=16 and chi=4 pass-2
cells marked * coincide with contamination (below); PR 1's own gain over base reproduces
(chi=64: 0.70 / 0.84 of base).

## Contamination (reported, not removed)
The machine was not exclusively ours: background load average was 3.6-5.8 throughout (WindowServer,
Orca UI), and another project compiled during several runs. `bench-driver.log` lists, per run,
processes seen after it: pass 1 chi=16 PR1 (3 rustc), pass 2 chi=4 PR1 (7 rustc), chi=8 PR3 and PR1
(an idle cargo only), chi=16 PR3 (3 rustc at ~78% CPU). All other 37 of 42 runs saw none. All my own
builds and tests had exited before the first timed run. The contaminated pairs are the reason for the
asterisks; the conclusion rests on the cells where both passes agree (chi=2, 8 and >=32).
