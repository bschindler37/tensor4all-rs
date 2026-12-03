# tensorci: per-entry reallocation in the batched branch of `update_pivots`

Measurement only. No library change is proposed on this branch; the ablation patch is applied locally for the measurement and reverted.

**Base:** upstream `main` at `1f84070d`.
**Machine:** Apple M3 only ([host.txt](host.txt), [rustc.txt](rustc.txt)), release build, one thread (`RAYON_NUM_THREADS=1`), f64. x86_64 not measured.

Each arm was run once: one warm-up, then the median of 5 fits. Min and median agree within 1–3 % in every row. These are pilot numbers on a desktop machine, not a controlled campaign.

## What is measured

In the batched branch of `update_pivots` (`crates/tensor4all-tensorci/src/tensorci2.rs`, Full pivoting), every panel entry is built as `i_multi.clone()` and then `extend`ed by the suffix. The clone has capacity for the prefix only, so the `extend` reallocates.

The owned `Vec<usize>` per entry is part of the batch callback contract (#1460: "the batch path must keep independently owned index vectors"). This experiment keeps that contract. The only change it measures is the reallocation.

[`probe.rs`](probe.rs) runs four arms per case, with the same function, options and seed (tol 1e-8, `max_iter` 30, seed 1):

| arm | entry point |
|---|---|
| `unbatched` | `crossinterpolate2(f, None, ..)`, the #1468 buffer-reuse branch |
| `batched` | `crossinterpolate2(f, Some(batched), ..)`, where `batched` evaluates `f` per entry |
| `matrix1x1` | `crossinterpolate2_matrix` with shape 1 × 1, the same function |
| `matrix2x2` | `crossinterpolate2_matrix` with shape 2 × 2, entry (i, j) = f(x)·(1 + i + 2j) |

A counting global allocator reports `alloc` and `realloc` calls and the bytes requested during each fit.

The four cases:
- `lorentz5d_d10`: 5 sites of dimension 10;
- `grouped3x4_d2`: 12 binary sites, 3 variables in grouped layout;
- `quantics20_d2`: 20 binary sites;
- `grouped3x8_d2`: 24 binary sites, 3 variables.

The functions are cheap on purpose, so that the solver's own overhead is visible.

[`ablation-with-capacity.patch`](ablation-with-capacity.patch) builds `full_idx` with `Vec::with_capacity(i.len() + j.len())` and `extend_from_slice`. It still allocates one owned vector per entry.

## Results

Full rows: [results.csv](results.csv) (baseline) and [results-with-capacity.csv](results-with-capacity.csv) (ablation). Ranks, sweep counts, final errors and evaluation counts are identical between the two files in every row.

**Reallocations.** Baseline `batched` minus `unbatched` is one extra `alloc` and one extra `realloc` per batched entry. For example, `lorentz5d_d10`: +34 206 allocs and +34 174 reallocs for 34 190 entries. With the patch, the reallocations of every arm drop to the `unbatched` level; the allocations are unchanged.

| case | arm | reallocs base → patch | median ms base → patch |
|---|---|---|---|
| lorentz5d_d10 | unbatched | 7 707 → 7 707 | 4.52 → 4.57 |
| lorentz5d_d10 | batched | 41 881 → 7 691 | 6.97 → 5.85 |
| lorentz5d_d10 | matrix2x2 | 163 114 → 14 070 | 28.6 → 22.9 |
| grouped3x4_d2 | batched | 20 772 → 7 802 | 6.56 → 6.02 |
| grouped3x4_d2 | matrix2x2 | 59 457 → 12 177 | 17.4 → 15.6 |
| quantics20_d2 | batched | 27 064 → 22 378 | 14.8 → 14.5 |
| quantics20_d2 | matrix2x2 | 52 941 → 31 271 | 27.7 → 26.7 |
| grouped3x8_d2 | batched | 134 530 → 49 929 | 49.2 → 46.6 |
| grouped3x8_d2 | matrix2x2 | 416 565 → 69 599 | 165.3 → 149.1 |

The `unbatched` rows changed by about 1 % and serve as the noise reference. The wall-time differences above are one run each. Read them as the size of the effect, 2–20 %, not as precise percentages.

**What the patch does not change.**
- **Allocations remain.** The owned vector per entry stays. After the patch, `batched` is still 1–28 % slower than `unbatched` (`lorentz5d_d10`: 5.85 vs 4.57 ms).
- **The matrix entry's own cost.** `matrix1x1` fits the same function at the same rank as the scalar arms, yet takes 1.3–1.8× the time of `batched`, with or without the patch. That cost is in the matrix entry's request and cache path. It is a separate question, not part of this experiment.

## Downstream context (not reproducible without the downstream crates)

[`downstream/`](downstream/) holds a phase profile of `crossinterpolate2_matrix` fits from a downstream integrator. The fits are complex-valued, with blocks of 2 × 2 to 4 × 4, D = 3 and tol 1e-8. The profile was taken with an instrumented copy of tensorci at `e66705d` ([instrumentation-e66705d.patch](downstream/instrumentation-e66705d.patch)), single-threaded.

There, panel assembly took 13–53 % of the wall time of self-energy fits (1–29 % in expectation fits). This covers building the index vectors, dropping them, and the panel matrix; the instrumentation adds roughly 10 %. Shares by class are in [range-table.md](downstream/range-table.md), in the "serial shares" column; per-unit rows are in [phase-shares-serial.txt](downstream/phase-shares-serial.txt), where category C is panel assembly.

These numbers motivated this experiment. The reproducible evidence is the probe above.

## Reproduce

```sh
RAYON_NUM_THREADS=1 python3 docs/experiments/tensorci-batched-panel-alloc/run.py
```

`run.py` builds `probe.rs` as a temporary example of `tensor4all-tensorci` with one build job, runs it, and writes `results.csv`, `host.txt` and `rustc.txt`. The ablation commands are in its docstring.
